# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
import os
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from irwkv.config.compilation import CompilationMode, CUDAGraphMode
from irwkv.config.model import ModelConfig
from irwkv.engine.arg_utils import EngineArgs
from irwkv.exceptions import IRWKVValidationError
from irwkv.model_executor.model_loader.reload import (
    finish_reload,
    record_metadata_for_reloading,
    start_reload,
    weight_update_active,
)
from irwkv.model_executor.model_loader.reload.direct import record_checkpoint_layout
from irwkv.model_executor.model_loader.reload.lifecycle import abort_reload
from irwkv.model_executor.models.config import RwkvForCausalLMConfig
from irwkv.model_executor.models.rwkv import (
    RwkvFeedForward,
    RwkvForCausalLM,
    RwkvModel,
    RwkvStateLayer,
    _load_flashrwkv2,
)
from irwkv.sampling_params import SamplingParams
from irwkv.utils.hashing import sha256
from irwkv.v1.attention.backend import AttentionCGSupport
from irwkv.v1.attention.backends.rwkv_attn import (
    RwkvAttentionBackend,
    RwkvAttentionMetadata,
    RwkvAttentionMetadataBuilder,
    RwkvStateSpec,
)
from irwkv.v1.core.kv_cache_manager import KVCacheManager
from irwkv.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from irwkv.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, MambaSpec
from irwkv.v1.request import Request
from irwkv.v1.worker.gpu.model_states.rwkv import (
    RwkvModelState,
    RwkvSampler,
    _RwkvSamplingGraph,
)


@pytest.mark.parametrize(
    ("architecture", "requested", "checkpoint_method", "expected"),
    [
        ("RwkvForCausalLM", None, None, "fp8"),
        ("Rwkv7sForCausalLM", None, None, "nvfp4_mixed"),
        ("Eagle3Rwkv7sForCausalLM", None, None, None),
        ("RwkvForCausalLM", "none", None, None),
        ("Rwkv7sForCausalLM", "bf16", None, None),
        ("Rwkv7sForCausalLM", "fp8", None, "fp8"),
        ("Rwkv7sForCausalLM", "nvfp4_mixed", None, "nvfp4_mixed"),
        ("Rwkv7sForCausalLM", None, "fp8", "fp8"),
        ("Rwkv7sForCausalLM", None, "nvfp4_mixed", "nvfp4_mixed"),
        ("RwkvForCausalLM", "nvfp4_mixed", None, ValueError),
        ("RwkvForCausalLM", None, "nvfp4_mixed", ValueError),
        ("RwkvForCausalLM", "awq", None, ValueError),
        ("Eagle3Rwkv7sForCausalLM", "fp8", None, ValueError),
        ("RwkvForCausalLM", None, "gptq", ValueError),
        ("RwkvForCausalLM", "bf16", "fp8", ValueError),
        ("Rwkv7sForCausalLM", "none", "nvfp4_mixed", ValueError),
        ("Rwkv7sForCausalLM", "fp8", "nvfp4_mixed", ValueError),
    ],
)
def test_rwkv_quantization_validation(
    architecture, requested, checkpoint_method, expected
):
    config = SimpleNamespace(
        architecture=architecture,
        hf_config=SimpleNamespace(),
        quantization=EngineArgs(quantization=requested).quantization,
        model_arch_config=SimpleNamespace(
            quantization_config=(
                None
                if checkpoint_method is None
                else {"quant_method": checkpoint_method}
            )
        ),
    )
    if expected is ValueError:
        with pytest.raises(ValueError, match="[Qq]uantization"):
            ModelConfig._verify_quantization(config)
    else:
        ModelConfig._verify_quantization(config)
        assert config.quantization == expected
        assert ModelConfig.is_nvfp4_quantized(config) == (expected == "nvfp4_mixed")


@pytest.mark.parametrize(
    ("rank", "mode", "requested", "checkpoint", "expected"),
    [
        (4, "bf16", None, None, None),
        (4, "fp8", None, None, "fp8"),
        (4, "nvfp4_mixed", None, None, "nvfp4_mixed"),
        (4, None, None, None, "nvfp4_mixed"),
        (0, "bf16", None, None, "nvfp4_mixed"),
        (4, "fp8", "bf16", None, None),
        (4, "bf16", None, "fp8", "fp8"),
        (None, None, None, None, ValueError),
        ("4", None, None, None, ValueError),
        (True, None, "fp8", None, ValueError),
        (-1, None, None, "fp8", ValueError),
    ],
)
def test_rwkv7s_expert_lora_quantization(rank, mode, requested, checkpoint, expected):
    hf = SimpleNamespace(expert_lora_rank=rank)
    if mode is not None:
        hf.low_precision_mode = mode
    config = SimpleNamespace(
        architecture="Rwkv7sForCausalLM",
        hf_config=hf,
        quantization=requested,
        model_arch_config=SimpleNamespace(
            quantization_config={"quant_method": checkpoint} if checkpoint else None
        ),
    )
    if expected is ValueError:
        with pytest.raises(ValueError, match="expert_lora_rank"):
            ModelConfig._verify_quantization(config)
    else:
        ModelConfig._verify_quantization(config)
        assert config.quantization == expected


@pytest.mark.parametrize("method", ["none", "bf16", "fp8"])
def test_rwkv7s_native_lora_requires_nvfp4(method):
    config = SimpleNamespace(
        architecture="Rwkv7sForCausalLM",
        hf_config=SimpleNamespace(expert_lora_rank=16, native_nvfp4_lora=True),
        quantization=method,
        model_arch_config=SimpleNamespace(quantization_config=None),
    )
    with pytest.raises(ValueError, match="native_nvfp4_lora"):
        ModelConfig._verify_quantization(config)


@pytest.mark.parametrize("hidden,intermediate", [(128, 192), (192, 128)])
def test_rwkv7s_native_lora_rejects_unaligned_experts(hidden, intermediate):
    from irwkv.model_executor.models.rwkv7s import Rwkv7sExperts

    config = SimpleNamespace(
        num_experts=4,
        hidden_size=hidden,
        moe_intermediate_size=intermediate,
        expert_lora_rank=16,
        native_nvfp4_lora=True,
    )
    with pytest.raises(ValueError, match="multiples of 128"):
        Rwkv7sExperts(config, precision="nvfp4")


@pytest.mark.parametrize("scale", [True, float("nan"), float("inf"), 1e39, -1e39])
def test_rwkv7s_expert_lora_rejects_invalid_scale(scale):
    from irwkv.model_executor.models.rwkv7s import Rwkv7sExperts

    config = SimpleNamespace(
        num_experts=4,
        hidden_size=128,
        moe_intermediate_size=256,
        expert_weight_only=True,
        expert_lora_rank=4,
        expert_lora_scale=scale,
    )
    with pytest.raises(ValueError, match="expert_lora_scale"):
        Rwkv7sExperts(config)


class _FakeStateHandle:
    def __init__(self, state: torch.Tensor) -> None:
        self.state = state
        self.materialized: list[torch.Tensor] = []

    @property
    def memory_layout(self) -> dict[str, int]:
        per_slot = self.state[0].numel() * self.state.element_size()
        return {
            "private_bytes_per_slot": 0,
            "bytes_per_slot": per_slot,
            "fixed_workspace_nbytes": 0,
            "total_nbytes": self.state.numel() * self.state.element_size(),
        }

    def reset_slots_(self, indices: torch.Tensor) -> None:
        self.state.index_fill_(0, indices.long(), 0)

    def copy_slots_(
        self,
        source: "_FakeStateHandle",
        source_indices: torch.Tensor,
        destination_indices: torch.Tensor,
    ) -> None:
        source_indices = source_indices.long()
        destination_indices = destination_indices.long()
        self.state.index_copy_(
            0, destination_indices, source.state.index_select(0, source_indices)
        )

    def materialize_slots_(self, indices: torch.Tensor) -> None:
        self.materialized.append(indices.clone())


def _fake_flashrwkv2() -> ModuleType:
    module: Any = ModuleType("flashrwkv2")
    module.__version__ = "0.2.0a12"

    module.prepare_tmix_wkv7_recurrent_fp32io16_state_from_tensor = _FakeStateHandle
    module.prepare_tmix_wkv7_recurrent_fp16_state_from_tensor = _FakeStateHandle
    module.prepare_tmix_wkv7_recurrent_metadata = lambda *args, **kwargs: (args, kwargs)
    for name in (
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
        "pretrain_cmix_shared_experts_bf16",
        "setup_sampling_states",
    ):
        setattr(module, name, lambda *args, **kwargs: None)
    return module


@pytest.fixture(autouse=True)
def _clear_flashrwkv2_cache():
    _load_flashrwkv2.cache_clear()
    yield
    _load_flashrwkv2.cache_clear()


def _state_irwkv_config(state_dtype: str = "float32") -> SimpleNamespace:
    hf_config = SimpleNamespace(
        hidden_size=128,
        head_size=64,
        num_attention_heads=2,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        cache_config=SimpleNamespace(
            mamba_ssm_cache_dtype=state_dtype,
            mamba_block_size=16,
            mamba_cache_mode="align",
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
        device_config=SimpleNamespace(device=torch.device("cpu")),
    )


@pytest.mark.parametrize("state_dtype", ["float32", "float16"])
@pytest.mark.parametrize("padded_page", [False, True])
def test_state_spec_and_caller_backed_slot_lifecycle(
    monkeypatch, state_dtype, padded_page
) -> None:
    monkeypatch.setitem(sys.modules, "flashrwkv2", _fake_flashrwkv2())
    irwkv_config = _state_irwkv_config(state_dtype)
    state_layer = RwkvStateLayer(irwkv_config, 2, "model.layers.0.rwkv_state")
    spec = state_layer.get_kv_cache_spec(irwkv_config)

    assert spec.mamba_type.get_class() is RwkvAttentionBackend
    assert (
        RwkvAttentionMetadataBuilder.get_cudagraph_support(irwkv_config, spec)
        is AttentionCGSupport.ALWAYS
    )
    assert spec.external_bytes_per_page == 0
    assert spec.external_fixed_memory_bytes == 0
    assert spec.num_prefill_checkpoint_blocks == 0

    num_slots = 3
    page_size = spec.page_size_bytes
    allocation_page_size = page_size * 3 // 2 if padded_page else page_size
    raw = torch.zeros((num_slots, 1, 1, allocation_page_size), dtype=torch.int8)
    state_layer.bind_kv_cache(raw[..., :page_size])
    tmix, handle, cmix = state_layer.get_layer_state(0)
    assert handle.state.shape == (num_slots, 2, 64, 64)
    assert handle.state.dtype == getattr(torch, state_dtype)
    assert spec.page_size_bytes == 2 * (
        2 * 128 * torch.empty((), dtype=torch.bfloat16).element_size()
        + 2 * 64 * 64 * handle.state.element_size()
    )
    assert tmix.dtype == cmix.dtype == torch.bfloat16
    assert handle.state.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
    tmix[1].fill_(1)
    handle.state[1].fill_(2)
    cmix[1].fill_(4)

    source = torch.tensor([1], dtype=torch.int32)
    destination = torch.tensor([2], dtype=torch.int32)
    state_layer.copy_state_slots(source, destination)
    assert torch.all(tmix[2] == 1)
    assert torch.all(handle.state[2] == 2)
    assert torch.all(cmix[2] == 4)

    state_layer.reset_state_slots(destination)
    assert torch.count_nonzero(tmix[2]) == 0
    assert torch.count_nonzero(handle.state[2]) == 0
    assert torch.count_nonzero(cmix[2]) == 0

    tmix[0].fill_(5)
    tmix[1].fill_(1)
    handle.state[0].fill_(6)
    handle.state[1].fill_(2)
    cmix[0].fill_(8)
    cmix[1].fill_(4)
    state_layer.copy_state_slots(
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([1, 0], dtype=torch.int32),
    )
    assert torch.all(tmix[0] == 1) and torch.all(tmix[1] == 5)
    assert torch.all(handle.state[0] == 2) and torch.all(handle.state[1] == 6)
    assert torch.all(cmix[0] == 4) and torch.all(cmix[1] == 8)
    assert torch.count_nonzero(raw.view(-1)[num_slots * page_size :]) == 0

    state_layer.materialize_state_slots(source)
    handles = []
    for layer_idx in range(2):
        layer_handle = state_layer.get_layer_state(layer_idx)[1]
        assert isinstance(layer_handle, _FakeStateHandle)
        handles.append(layer_handle)
    assert all(
        len(layer_handle.materialized) == 1
        and torch.equal(layer_handle.materialized[0], source)
        for layer_handle in handles
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires FlashRWKV2 CUDA")
@pytest.mark.parametrize(
    ("heads", "state_dtype"),
    [(40, "float16"), (64, "float16"), (12, "float16"), (64, "float32")],
)
def test_bound_wkv_slots_budget_and_materialize_after_copy(heads, state_dtype) -> None:
    config = _state_irwkv_config(state_dtype)
    config.model_config.hf_config.num_attention_heads = heads
    config.model_config.hf_config.hidden_size = heads * 64
    config.device_config.device = torch.device("cuda")
    layer = RwkvStateLayer(config, 2, "model.layers.0.rwkv_state")
    spec = layer.get_kv_cache_spec(config)
    assert spec.external_fixed_memory_bytes == 0
    batch = 16
    raw = torch.zeros(
        (2 * batch, spec.page_size_bytes), dtype=torch.uint8, device="cuda"
    )
    layer.bind_kv_cache(raw)
    state = layer.get_layer_state(layer.num_local_layers - 1)[1]
    private = state.memory_layout["private_bytes_per_slot"]
    assert (private > 0) == (state_dtype == "float16" and heads in (40, 64))
    assert spec.external_bytes_per_page == layer.num_local_layers * private
    cu = torch.arange(batch + 1, dtype=torch.int32, device="cuda")
    source, destination = cu[:-1], cu[:-1] + batch
    flash = _load_flashrwkv2()
    infer = (
        flash.infer_tmix_wkv7_recurrent_fp16_forward_varlen
        if state_dtype == "float16"
        else flash.infer_tmix_wkv7_recurrent_fp32io16_forward_varlen
    )
    ones = torch.ones((batch, heads, 64), dtype=torch.bfloat16, device="cuda")
    zeros = torch.zeros_like(ones)
    slot_values = (source + 1).to(torch.bfloat16).view(batch, 1, 1)
    # Unit decay preserves both distinguishable updates across the slot copy.
    decay_logits = torch.full_like(ones, -100)
    for values in (slot_values, 2 * slot_values):
        infer(
            ones,
            decay_logits,
            ones,
            ones * values,
            zeros,
            zeros,
            state=state,
            cu_seqlens=cu,
            state_indices=source,
            max_seqlen=1,
        )
    layer.copy_state_slots(source, destination)
    layer.reset_state_slots(source)
    layer.materialize_state_slots(torch.cat((source, destination)))
    # The last layer's WKV base occupies the tail of the caller-backed allocation.
    wkv = raw.flatten().view(layer.state_dtype)[-2 * batch * heads * 64**2 :]
    source_state, copied_state = wkv.view(2 * batch, heads, 64, 64).chunk(2)
    assert torch.count_nonzero(source_state) == 0
    assert torch.all(copied_state == (3 * slot_values).unsqueeze(-1))


def test_live_metadata_reuses_tensors_per_graph_descriptor() -> None:
    builder = object.__new__(RwkvAttentionMetadataBuilder)
    builder.kv_cache_spec = SimpleNamespace(num_speculative_blocks=0)
    builder._device = torch.device("cpu")
    builder._live_buffers = {}
    builder._live_query_layouts = {}
    builder._captured_descriptors = set()
    prepared_ticket = object()
    builder._state_layer = SimpleNamespace(
        warmup_live_metadata=lambda metadata: None,
        prepare_metadata_ticket=lambda metadata: prepared_ticket,
    )

    query_start_loc = torch.tensor([0, 2, 4], dtype=torch.int32)
    metadata = SimpleNamespace(
        num_reqs=2,
        num_actual_tokens=4,
        max_query_len=4,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
    )
    state_indices = torch.tensor([[1], [2]], dtype=torch.int32)

    first = builder._build_live(metadata, state_indices, for_capture=True)
    second = builder._build_live(metadata, state_indices, for_capture=True)
    runtime_query_start_loc = torch.tensor([0, 3, 3], dtype=torch.int32)
    runtime_metadata = SimpleNamespace(
        num_reqs=2,
        num_actual_tokens=4,
        max_query_len=4,
        query_start_loc=runtime_query_start_loc,
        query_start_loc_cpu=runtime_query_start_loc,
    )
    runtime = builder._build_live(
        runtime_metadata,
        state_indices,
        for_capture=False,
    )
    versions = (
        runtime.cu_seqlens._version,
        runtime.num_active_tokens._version,
        runtime.num_active_sequences._version,
    )
    repeated_runtime = builder._build_live(
        runtime_metadata,
        state_indices,
        for_capture=False,
    )
    repeated_versions = (
        repeated_runtime.cu_seqlens._version,
        repeated_runtime.num_active_tokens._version,
        repeated_runtime.num_active_sequences._version,
    )
    changed_runtime = builder._build_live(
        metadata,
        state_indices,
        for_capture=False,
    )
    other_query_start_loc = torch.tensor([0, 2], dtype=torch.int32)
    other_metadata = SimpleNamespace(
        num_reqs=1,
        num_actual_tokens=2,
        max_query_len=2,
        query_start_loc=other_query_start_loc,
        query_start_loc_cpu=other_query_start_loc,
    )
    other = builder._build_live(
        other_metadata,
        torch.tensor([[3]], dtype=torch.int32),
        for_capture=True,
    )

    assert first.cu_seqlens is second.cu_seqlens
    assert first.state_indices is second.state_indices
    assert first.cu_seqlens is runtime.cu_seqlens
    assert first.state_indices is runtime.state_indices
    assert repeated_runtime.cu_seqlens is runtime.cu_seqlens
    assert versions == repeated_versions
    assert repeated_versions == (
        changed_runtime.cu_seqlens._version - 1,
        changed_runtime.num_active_tokens._version - 1,
        changed_runtime.num_active_sequences._version - 1,
    )
    assert changed_runtime.num_active_sequences.item() == 2
    assert other.cu_seqlens is not first.cu_seqlens
    assert other.state_indices is not first.state_indices
    assert first.max_seqlen_capacity == metadata.max_query_len
    assert first.max_seqlen == metadata.max_query_len
    assert runtime.max_seqlen == runtime_metadata.max_query_len
    assert runtime.validated_metadata is None

    eager_query_start_loc = torch.tensor([0, 3], dtype=torch.int32)
    eager_metadata = SimpleNamespace(
        num_reqs=1,
        num_actual_tokens=3,
        max_query_len=3,
        query_start_loc=eager_query_start_loc,
        query_start_loc_cpu=eager_query_start_loc,
    )
    eager = builder._build_live(
        eager_metadata,
        torch.tensor([[4]], dtype=torch.int32),
        for_capture=False,
    )
    assert eager.validated_metadata is prepared_ticket


def test_live_metadata_prepares_and_retains_each_capture_ticket(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "flashrwkv2", _fake_flashrwkv2())
    irwkv_config = _state_irwkv_config()
    state_layer = RwkvStateLayer(irwkv_config, 1, "model.layers.0.rwkv_state")
    spec = state_layer.get_kv_cache_spec(irwkv_config)
    raw = torch.zeros((1, 1, 1, spec.page_size_bytes), dtype=torch.int8)
    state_layer.bind_kv_cache(raw)
    metadata = RwkvAttentionMetadata(
        cu_seqlens=torch.tensor([0, 1], dtype=torch.int32),
        state_indices=torch.tensor([0], dtype=torch.int32),
        batch_size=1,
        max_seqlen=1,
        token_capacity=1,
        sequence_capacity=1,
        max_seqlen_capacity=1,
        num_active_tokens=torch.tensor([0], dtype=torch.int32),
        num_active_sequences=torch.tensor([0], dtype=torch.int32),
        retain_ticket=True,
    )

    state_layer.warmup_live_metadata(metadata)
    warmup_ticket = state_layer._live_graph_tickets[-1]
    capture_ticket = state_layer.prepare_metadata_ticket(metadata)
    next_capture_ticket = state_layer.prepare_metadata_ticket(metadata)

    assert capture_ticket is not warmup_ticket
    assert next_capture_ticket is not capture_ticket
    assert len(state_layer._live_graph_tickets) == 3
    assert state_layer._live_graph_tickets[0] is warmup_ticket
    assert state_layer._live_graph_tickets[1] is capture_ticket
    assert state_layer._live_graph_tickets[2] is next_capture_ticket


@pytest.mark.usefixtures("_single_rank")
def test_feed_forward_loads_value_weight_for_provider() -> None:
    config = SimpleNamespace(hidden_size=2, intermediate_size=8, rwkv_lora=None)
    feed_forward = RwkvFeedForward(config, prefix="model.layers.0.mlp")
    checkpoint_weight = torch.arange(16, dtype=torch.bfloat16).view(2, 8)
    param = feed_forward.value.weight
    param.weight_loader(param, checkpoint_weight)

    assert torch.equal(param, checkpoint_weight.T.contiguous())


@pytest.mark.parametrize("fold_embedding_norm", [True, False])
def test_model_folds_embedding_norm_after_loading(monkeypatch, fold_embedding_norm):
    module: Any = _fake_flashrwkv2()
    module.infer_embedding_ln0_forward_varlen = lambda embedding, weight, bias, eps: (
        torch.nn.functional.layer_norm(
            embedding, (embedding.shape[-1],), weight, bias, eps
        ).to(torch.bfloat16)
    )
    monkeypatch.setitem(sys.modules, "flashrwkv2", module)
    monkeypatch.setattr(
        "irwkv.model_executor.models.rwkv.get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True),
    )
    model = object.__new__(RwkvModel)
    torch.nn.Module.__init__(model)
    embedding = torch.arange(32, dtype=torch.bfloat16).view(8, 4)
    model.embed_tokens = SimpleNamespace(weight=torch.nn.Parameter(embedding.clone()))
    model.embedding_norm = torch.nn.LayerNorm(4, dtype=torch.bfloat16)
    model.config = SimpleNamespace(layer_norm_epsilon=1e-5)
    model.layers = torch.nn.ModuleList()
    model.start_layer = 0
    model.end_layer = 0
    model._fold_embedding_norm = fold_embedding_norm
    model._embedding_norm_folded = False
    model._embedding_norm_folded_buffer = torch.tensor(False)
    expected = torch.nn.functional.layer_norm(
        embedding,
        (4,),
        model.embedding_norm.weight,
        model.embedding_norm.bias,
        model.config.layer_norm_epsilon,
    ).to(torch.bfloat16)

    model.process_weights_after_loading()

    assert model._embedding_norm_folded == fold_embedding_norm
    assert model.embed_tokens.weight.dtype == torch.bfloat16
    assert torch.equal(
        model.embed_tokens.weight, expected if fold_embedding_norm else embedding
    )


@pytest.mark.parametrize(
    ("saved_folded", "enable_prompt_embeds"),
    [(False, False), (False, True), (True, False), (True, True)],
)
def test_tensorized_embedding_norm_state(
    monkeypatch, saved_folded, enable_prompt_embeds
):
    module: Any = _fake_flashrwkv2()
    module.infer_embedding_ln0_forward_varlen = lambda x, weight, bias, eps: (
        torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, eps).to(
            torch.bfloat16
        )
    )
    monkeypatch.setitem(sys.modules, "flashrwkv2", module)
    monkeypatch.setattr(
        "irwkv.model_executor.models.rwkv.get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True),
    )
    model = object.__new__(RwkvModel)
    torch.nn.Module.__init__(model)
    embedding = torch.arange(32, dtype=torch.bfloat16).view(8, 4)
    model.embedding_norm = torch.nn.LayerNorm(4, dtype=torch.bfloat16)
    folded = torch.nn.functional.layer_norm(
        embedding,
        (4,),
        model.embedding_norm.weight,
        model.embedding_norm.bias,
        1e-5,
    ).to(torch.bfloat16)
    model.embed_tokens = SimpleNamespace(
        weight=torch.nn.Parameter((folded if saved_folded else embedding).clone())
    )
    model.config = SimpleNamespace(layer_norm_epsilon=1e-5)
    model._fold_embedding_norm = not enable_prompt_embeds
    model._embedding_norm_folded = False
    model._embedding_norm_folded_buffer = torch.tensor(saved_folded)
    outer = object.__new__(RwkvForCausalLM)
    torch.nn.Module.__init__(outer)
    outer.model = model

    if saved_folded and enable_prompt_embeds:
        with pytest.raises(ValueError, match="Reserialize"):
            outer.process_weights_after_tensorizer_loading()
        return
    outer.process_weights_after_tensorizer_loading()
    assert model._embedding_norm_folded == (not enable_prompt_embeds)
    assert torch.equal(
        model.embed_tokens.weight, embedding if enable_prompt_embeds else folded
    )


def test_align_state_advance_uses_execution_owned_token_counts() -> None:
    copies: list[tuple[torch.Tensor, torch.Tensor]] = []
    resets: list[torch.Tensor] = []
    state_layer = SimpleNamespace(
        prefix="model.layers.0.rwkv_state",
        copy_state_slots=lambda source, destination: copies.append(
            (source.clone(), destination.clone())
        ),
        reset_state_slots=lambda slots: resets.append(slots.clone()),
    )
    model_state = object.__new__(RwkvModelState)
    model_state._align_mode = True
    model_state._block_size = 16
    model_state._state_block_columns = np.array([0, 0], dtype=np.int32)
    model_state._state_num_computed_tokens = np.array([15, 16], dtype=np.int64)
    model_state._state_layer = state_layer
    model_state._rwkv_group_id = 0
    model_state.device = torch.device("cpu")

    input_batch = SimpleNamespace(
        num_reqs=2,
        idx_mapping_np=np.array([0, 1]),
        num_computed_tokens_np=np.array([31, 32], dtype=np.int32),
        num_scheduled_tokens=np.array([1, 1], dtype=np.int32),
    )
    block_table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    model_state.preprocess_state(
        input_batch,
        (block_table,),
        SimpleNamespace(kv_cache_groups=[]),
        torch.empty(0),
    )

    assert len(copies) == 1
    assert not resets
    assert torch.equal(copies[0][0], torch.tensor([3], dtype=torch.int32))
    assert torch.equal(copies[0][1], torch.tensor([4], dtype=torch.int32))
    assert np.array_equal(
        model_state._state_block_columns, np.array([0, 1], dtype=np.int32)
    )
    assert np.array_equal(model_state._state_num_computed_tokens, np.array([16, 17]))


def test_align_state_advance_resets_new_request_destination() -> None:
    resets: list[torch.Tensor] = []
    state_layer = SimpleNamespace(
        prefix="model.layers.0.rwkv_state",
        copy_state_slots=lambda source, destination: None,
        reset_state_slots=lambda slots: resets.append(slots.clone()),
    )
    model_state = object.__new__(RwkvModelState)
    model_state._align_mode = True
    model_state._block_size = 16
    model_state._state_block_columns = np.array([-1], dtype=np.int32)
    model_state._state_num_computed_tokens = np.array([0], dtype=np.int64)
    model_state._state_layer = state_layer
    model_state._rwkv_group_id = 0
    model_state.device = torch.device("cpu")

    input_batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping_np=np.array([0]),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        num_scheduled_tokens=np.array([32], dtype=np.int32),
    )
    block_table = torch.tensor([[7, 9]], dtype=torch.int32)
    model_state.preprocess_state(
        input_batch,
        (block_table,),
        SimpleNamespace(kv_cache_groups=[]),
        torch.empty(0),
    )

    assert len(resets) == 1
    assert torch.equal(resets[0], torch.tensor([9], dtype=torch.int32))
    assert np.array_equal(model_state._state_block_columns, np.array([1]))
    assert np.array_equal(model_state._state_num_computed_tokens, np.array([32]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires FlashRWKV2 CUDA")
def test_align_state_transfer_bounds_workspace_with_overlapping_slots() -> None:
    slots, layers, heads, dim = 16, 8, 2, 64
    device = torch.device("cuda")
    config = _state_irwkv_config()
    config.device_config.device = device
    layer = RwkvStateLayer(config, layers, "model.layers.0.rwkv_state")
    spec = layer.get_kv_cache_spec(config)
    raw = torch.zeros((slots, spec.page_size_bytes), dtype=torch.uint8, device=device)
    layer.bind_kv_cache(raw)
    wkv_bytes = layers * slots * heads * dim**2 * torch.float32.itemsize
    state = (
        raw.flatten()[-wkv_bytes:]
        .view(torch.float32)
        .view(layers, slots, heads, dim, dim)
    )
    markers = torch.arange(1, slots + 1, dtype=torch.float32, device=device)
    state.copy_(markers.view(1, slots, 1, 1, 1))

    model_state = object.__new__(RwkvModelState)
    model_state.device = device
    model_state._align_mode = True
    model_state._block_size = 16
    model_state._state_block_columns = np.zeros(slots, dtype=np.int32)
    model_state._state_num_computed_tokens = np.full(slots, 16, dtype=np.int64)
    model_state._state_layer = layer
    model_state._rwkv_group_id = 0
    input_batch = SimpleNamespace(
        num_reqs=slots,
        idx_mapping_np=np.arange(slots),
        num_scheduled_tokens=np.ones(slots, dtype=np.int32),
    )
    source = torch.arange(slots, dtype=torch.int32, device=device)
    block_table = torch.stack((source, source.roll(-1)), dim=-1)

    torch.accelerator.reset_peak_memory_stats()
    baseline = torch.accelerator.memory_allocated()
    prior_sync_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        model_state.preprocess_state(
            input_batch,
            (block_table,),
            SimpleNamespace(kv_cache_groups=[]),
            torch.empty(0),
        )
    finally:
        torch.cuda.set_sync_debug_mode(prior_sync_mode)
    assert torch.accelerator.max_memory_allocated() - baseline < 2 * wkv_bytes // layers
    assert torch.equal(state[:, :, 0, 0, 0], markers.roll(1).expand(layers, -1))


def _block_hashed_request(request_id: str, token_ids: list[int]) -> Request:
    params = SamplingParams(max_tokens=64)
    params.update_from_generation_config({}, eos_token_id=0)
    return Request(
        request_id=request_id,
        prompt_token_ids=token_ids,
        sampling_params=params,
        block_hasher=get_request_block_hasher(16, sha256),
    )


@pytest.mark.parametrize(
    ("spec_cls", "cached_blocks", "continuation_hit"),
    [(MambaSpec, {0}, 16), (RwkvStateSpec, {0, 2}, 48)],
)
def test_align_continuation_resumes_from_latest_committed_state(
    spec_cls, cached_blocks, continuation_hit
) -> None:
    """A finished RWKV turn keeps only its latest committed state, so the next
    turn resumes there instead of at the previous prompt boundary."""
    init_none_hash(sha256)
    spec = spec_cls(
        block_size=16, shapes=((1,),), dtypes=(torch.float32,), mamba_cache_mode="align"
    )
    manager = KVCacheManager(
        KVCacheConfig(
            num_blocks=16,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(["state"], spec)],
            prefix_cache_retention_interval=0,
        ),
        max_model_len=128,
        scheduler_block_size=16,
        hash_block_size=16,
    )
    turn = _block_hashed_request("turn", list(range(1, 21)))
    for chunk in (16, 4):
        assert manager.allocate_slots(turn, chunk) is not None
        turn.num_computed_tokens += chunk
        manager.new_step_starts()
    # Decode consumes each sampled token in the following step; the final
    # sampled token is never consumed, so 51 of 52 tokens reach the state.
    for token in range(100, 131):
        turn.append_output_token_ids(token)
        assert manager.allocate_slots(turn, 1) is not None
        turn.num_computed_tokens += 1
        manager.new_step_starts()
    turn.append_output_token_ids(131)
    # Only the prompt boundary goes to a connector; superseded latest
    # checkpoints are not offloaded.
    (state_manager,) = manager.coordinator.single_type_managers
    assert [
        boundary
        for *_, boundary in state_manager.take_pending_boundary_state_offloads()
    ] == [16]
    manager.free(turn)

    pool = manager.block_pool
    assert {
        i
        for i, block_hash in enumerate(turn.block_hashes)
        if pool.get_cached_block(block_hash, kv_cache_group_ids=[0]) is not None
    } == cached_blocks
    continuation = _block_hashed_request(
        "continuation", [*turn.all_token_ids, *range(200, 210)]
    )
    _, num_computed_tokens, _ = manager.get_computed_blocks(continuation)
    assert num_computed_tokens == continuation_hit


def _config() -> SimpleNamespace:
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(),
        dtype=torch.bfloat16,
        architecture="RwkvForCausalLM",
        supports_mamba_prefix_caching=True,
        max_model_len=1024,
        enforce_eager=False,
        logprobs_mode="raw_logprobs",
        return_sampling_mask=False,
        enable_trace_replay=False,
        quantization=None,
        quantization_config=None,
    )
    cache_config = SimpleNamespace(
        enable_prefix_caching=False,
        mamba_cache_mode="none",
        mamba_block_size=None,
        block_size=16,
        mamba_cache_dtype="auto",
        mamba_ssm_cache_dtype="auto",
        kv_offloading_size=None,
    )
    return SimpleNamespace(
        use_v2_model_runner=True,
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(
            enable_chunked_prefill=True,
            async_scheduling=None,
            max_num_batched_tokens=8192,
            max_num_seqs=512,
        ),
        quant_config=None,
        kv_transfer_config=None,
        mamba_config=SimpleNamespace(enable_stochastic_rounding=False),
        compilation_config=SimpleNamespace(
            mode=None,
            cudagraph_mode=None,
            max_cudagraph_capture_size=None,
            cudagraph_capture_sizes=None,
        ),
    )


@pytest.mark.parametrize(
    ("quantization", "state_dtype"),
    [(None, "float16"), ("fp8", "float32"), ("nvfp4_mixed", "float32")],
)
def test_config_uses_bf16_shift_and_full_graph_defaults(
    quantization, state_dtype
) -> None:
    irwkv_config = _config()
    irwkv_config.model_config.quantization = quantization
    RwkvForCausalLMConfig.verify_and_update_config(irwkv_config)

    assert irwkv_config.cache_config.mamba_cache_dtype == "bfloat16"
    assert irwkv_config.cache_config.mamba_ssm_cache_dtype == state_dtype
    assert not irwkv_config.cache_config.enable_prefix_caching
    assert irwkv_config.cache_config.mamba_cache_mode == "none"
    assert irwkv_config.cache_config.mamba_block_size == 1024
    assert irwkv_config.scheduler_config.async_scheduling is None
    assert irwkv_config.compilation_config.mode == CompilationMode.NONE
    assert irwkv_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL
    assert irwkv_config.model_config.hf_config.head_dtype == "float32"
    assert irwkv_config.compilation_config.max_cudagraph_capture_size == 8192
    assert 1024 in irwkv_config.compilation_config.cudagraph_capture_sizes
    assert 5120 in irwkv_config.compilation_config.cudagraph_capture_sizes
    assert 8192 in irwkv_config.compilation_config.cudagraph_capture_sizes


@pytest.mark.parametrize("architecture", ["RwkvForCausalLM", "LlamaForCausalLM"])
@pytest.mark.parametrize("explicit", [None, True, False])
def test_rwkv_prefix_cache_default_preserves_explicit_choice(architecture, explicit):
    args = EngineArgs(model=".", enable_prefix_caching=explicit)
    config = SimpleNamespace(
        architecture=architecture,
        is_chunked_prefill_supported=True,
        is_prefix_caching_supported=True,
        runner_type="generate",
    )
    args._set_default_chunked_prefill_and_prefix_caching_args(config)
    expected = architecture != "RwkvForCausalLM" if explicit is None else explicit
    assert args.enable_prefix_caching is expected


@pytest.mark.parametrize("state_dtype", ["float32", "float16"])
def test_config_accepts_explicit_rwkv_prefix_cache(state_dtype) -> None:
    irwkv_config = _config()
    irwkv_config.cache_config.enable_prefix_caching = True
    irwkv_config.cache_config.mamba_ssm_cache_dtype = state_dtype
    RwkvForCausalLMConfig.verify_and_update_config(irwkv_config)
    assert irwkv_config.cache_config.mamba_ssm_cache_dtype == state_dtype
    assert irwkv_config.cache_config.enable_prefix_caching
    assert irwkv_config.cache_config.mamba_cache_mode == "align"
    assert irwkv_config.cache_config.mamba_block_size == 16


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("dtype", torch.float16, "--dtype bfloat16"),
        ("mamba_cache_dtype", "float16", "shift state requires bfloat16"),
        ("mamba_ssm_cache_dtype", "bfloat16", "WKV state supports float16 or float32"),
    ],
)
def test_config_requires_flashrwkv2_numerical_contract(field, value, message) -> None:
    irwkv_config = _config()
    target = (
        irwkv_config.model_config if field == "dtype" else irwkv_config.cache_config
    )
    setattr(target, field, value)
    with pytest.raises(ValueError, match=message):
        RwkvForCausalLMConfig.verify_and_update_config(irwkv_config)


def test_head_preserves_provider_fp32_logits_and_trims_padding(monkeypatch) -> None:
    module: Any = _fake_flashrwkv2()
    logits = torch.tensor([[1.0001, 1.0002, -4.0]], dtype=torch.float32)
    module.infer_head_linear_all_forward_varlen = lambda hidden, weight: logits
    monkeypatch.setitem(sys.modules, "flashrwkv2", module)
    model = SimpleNamespace(
        config=SimpleNamespace(vocab_size=2),
        lm_head=SimpleNamespace(weight=torch.empty(3, 4, dtype=torch.bfloat16)),
        logits_processor=lambda head, values: values,
    )
    result = RwkvForCausalLM.compute_logits(
        model, torch.zeros(1, 4, dtype=torch.bfloat16)
    )
    assert result.dtype == torch.float32
    assert torch.equal(result, logits[:, :2])
    assert result[0, 1] > result[0, 0]


_LORA = {
    "r": 4,
    "lora_alpha": 8,
    "use_nora": True,
    "target_modules": ["r_proj", "o_proj", "mlp.value", "lm_head"],
}


def _tiny_model_irwkv_config(rwkv_lora: dict | None) -> SimpleNamespace:
    irwkv_config = _state_irwkv_config()
    irwkv_config.model_config.enable_prompt_embeds = False
    irwkv_config.model_config.hf_config = SimpleNamespace(
        architecture_version="rwkv7",
        head_size=64,
        hidden_size=128,
        num_attention_heads=2,
        intermediate_size=512,
        num_hidden_layers=2,
        decay_low_rank_dim=8,
        a_low_rank_dim=8,
        v_low_rank_dim=8,
        gate_low_rank_dim=8,
        group_norm_epsilon=64e-5,
        layer_norm_epsilon=1e-5,
        vocab_size=256,
        tie_word_embeddings=False,
        rwkv_lora=rwkv_lora,
    )
    return irwkv_config


@pytest.fixture
def _single_rank(monkeypatch, default_irwkv_config):
    group = SimpleNamespace(
        rank_in_group=0, world_size=1, is_first_rank=True, is_last_rank=True
    )
    monkeypatch.setattr("irwkv.distributed.parallel_state._TP", group)
    monkeypatch.setattr("irwkv.distributed.parallel_state._PP", group)


def test_config_accepts_rwkv_lora() -> None:
    irwkv_config = _config()
    irwkv_config.model_config.hf_config.rwkv_lora = dict(_LORA)
    RwkvForCausalLMConfig.verify_and_update_config(irwkv_config)


@pytest.mark.parametrize(
    ("rwkv_lora", "message"),
    [
        ({**_LORA, "lora_dropout": 0.0}, "exactly the keys"),
        ({k: v for k, v in _LORA.items() if k != "use_nora"}, "exactly the keys"),
        ({**_LORA, "r": 0}, "positive integer"),
        ({**_LORA, "r": True}, "positive integer"),
        ({**_LORA, "lora_alpha": "8"}, "finite number"),
        ({**_LORA, "use_nora": 1}, "must be a bool"),
        ({**_LORA, "target_modules": []}, "target_modules"),
        ({**_LORA, "target_modules": ["q_proj"]}, "target_modules"),
        ({**_LORA, "target_modules": "r_proj"}, "target_modules"),
    ],
)
def test_config_rejects_invalid_rwkv_lora(rwkv_lora, message) -> None:
    irwkv_config = _config()
    irwkv_config.model_config.hf_config.rwkv_lora = rwkv_lora
    with pytest.raises(ValueError, match=message):
        RwkvForCausalLMConfig.verify_and_update_config(irwkv_config)


@pytest.mark.usefixtures("_single_rank")
def test_lora_registers_fp32_peft_adapters_loaded_in_place() -> None:
    base = RwkvForCausalLM(irwkv_config=_tiny_model_irwkv_config(None))
    model = RwkvForCausalLM(irwkv_config=_tiny_model_irwkv_config(_LORA))
    adapters = {
        name: param for name, param in model.named_parameters() if ".lora_" in name
    }
    expected = {"lm_head.lora_A.weight": (4, 128), "lm_head.lora_B.weight": (256, 4)}
    for layer in range(2):
        for module, in_features in (
            ("linear_attn.r_proj", 128),
            ("linear_attn.o_proj", 128),
            ("mlp.value", 512),
        ):
            prefix = f"model.layers.{layer}.{module}"
            expected[f"{prefix}.lora_A.weight"] = (4, in_features)
            expected[f"{prefix}.lora_B.weight"] = (128, 4)

    assert {name for name, _ in base.named_parameters()} == {
        name for name, _ in model.named_parameters()
    } - set(adapters)
    assert {name: tuple(param.shape) for name, param in adapters.items()} == expected
    assert all(param.dtype == torch.float32 for param in adapters.values())
    assert all(not param.any() for param in adapters.values())
    assert model.lm_head.lora_scale == 2.0
    assert model.lm_head.use_nora

    loaded = model.load_weights(
        (name, param.T if name.endswith(".mlp.value.weight") else param)
        for name, param in base.named_parameters()
    )
    assert loaded == {name for name, _ in base.named_parameters()}
    assert all(not param.any() for param in adapters.values())

    weights = {name: torch.randn(shape) for name, shape in expected.items()}
    first_name = next(iter(weights))
    assert model.load_weights([(first_name, weights[first_name])]) == {first_name}
    storage = {name: param.data_ptr() for name, param in adapters.items()}
    assert model.load_weights(weights.items()) == set(expected)
    for name, param in adapters.items():
        assert param.data_ptr() == storage[name]
        assert param.dtype == torch.float32
        assert torch.equal(param, weights[name])


def _tiny_rwkv7s_model(monkeypatch, lora, *, quantization=None, **kwargs):
    from transformers import Rwkv7sConfig

    from irwkv.model_executor.models.rwkv7s import Rwkv7sForCausalLM

    flash: Any = _fake_flashrwkv2()
    flash.prepare_cmix_rosa_state = MagicMock()
    flash.infer_head_linear_all_forward_varlen = torch.nn.functional.linear
    monkeypatch.setitem(sys.modules, "flashrwkv2", flash)
    config = _state_irwkv_config()
    config.num_speculative_tokens = 0
    config.model_config.max_model_len = 128
    config.model_config.enable_prompt_embeds = True
    config.model_config.quantization = quantization
    config.model_config.hf_config = Rwkv7sConfig(
        hidden_size=128, vocab_size=256, num_hidden_layers=1, rwkv_lora=lora, **kwargs
    )
    return Rwkv7sForCausalLM(irwkv_config=config)


@pytest.mark.usefixtures("_single_rank")
@pytest.mark.parametrize(("mode", "edge_layers"), [("direct", 1), ("layerwise", 0)])
@torch.no_grad()
def test_rwkv7s_expert_lora_reload_preserves_packed_base(
    monkeypatch, mode, edge_layers
):
    from irwkv.model_executor.model_loader.utils import get_missing_weights

    monkeypatch.setenv("IRWKV_RELOAD_MODE", mode)
    model = _tiny_rwkv7s_model(
        monkeypatch,
        None,
        quantization="nvfp4_mixed",
        expert_weight_only=True,
        low_precision_edge_layers=edge_layers,
        num_experts=2,
        moe_intermediate_size=256,
        expert_lora_rank=4,
        expert_lora_scale=0.5,
    )
    record_metadata_for_reloading(model)
    experts = model.model.layers[0].mlp.experts
    prefix = "model.layers.0.mlp.experts."
    factors = {
        prefix + name: torch.full(shape, i, dtype=torch.bfloat16)
        for i, (name, shape) in enumerate(
            {
                "up_proj_lora_a": (2, 4, 128),
                "up_proj_lora_b": (2, 256, 4),
                "down_proj_lora_a": (2, 4, 256),
                "down_proj_lora_b": (2, 128, 4),
            }.items(),
            1,
        )
    }
    base = {
        prefix + name: torch.full_like(t, 2)
        for name, t in experts.state_dict().items()
        if prefix + name not in factors
    }
    checkpoint = dict(base)
    if edge_layers:
        checkpoint.update({k: -v for k, v in factors.items()})
    assert model.load_weights(checkpoint.items()) == set(checkpoint)
    params = set(dict(model.named_parameters())) - factors.keys()
    assert not get_missing_weights(model, params)
    first = next(iter(factors))
    assert get_missing_weights(model, params | {first}) == factors.keys() - {first}
    for name, value in factors.items():
        expected = -value if edge_layers else torch.zeros_like(value)
        torch.testing.assert_close(model.get_parameter(name), expected)
    record_checkpoint_layout(model)
    model.process_weights_after_loading()
    pointers = {k: v.data_ptr() for k, v in experts.state_dict().items()}
    config = SimpleNamespace(
        dtype=torch.bfloat16, word_embeddings_untied_by_checkpoint=False
    )
    start_reload(model)
    assert model.load_weights([(first, factors[first])]) == {first}
    with pytest.raises(ValueError, match="missing.*lora"):
        finish_reload(model, config, torch.device("cpu"))

    start_reload(model)
    for name, value in factors.items():
        assert model.load_weights([(name, value)]) == {name}
    finish_reload(model, config, torch.device("cpu"))
    restored = base | factors
    for name, tensor in experts.state_dict().items():
        assert tensor.data_ptr() == pointers[name]
        torch.testing.assert_close(tensor, restored[prefix + name], atol=0, rtol=0)

    start_reload(model)
    packed = prefix + "up_proj"
    model.load_weights([(packed, base[packed])])
    with pytest.raises(ValueError, match="missing.*up_proj_scale"):
        finish_reload(model, config, torch.device("cpu"))

    # Level-2 sleep discards parameters. IPC resends packed bases and factors.
    for param in experts.parameters():
        param.zero_()
    start_reload(model)
    assert model.load_weights(restored.items()) == set(restored)
    finish_reload(model, config, torch.device("cpu"))
    for name, tensor in experts.state_dict().items():
        assert tensor.data_ptr() == pointers[name]
        torch.testing.assert_close(tensor, restored[prefix + name], atol=0, rtol=0)


@pytest.mark.usefixtures("_single_rank")
@pytest.mark.parametrize("mode", ["layerwise", "direct"])
@pytest.mark.parametrize("use_nora", [False, True])
@torch.no_grad()
def test_rwkv7s_lora_reload_matches_folded_bf16(monkeypatch, mode, use_nora):
    monkeypatch.setenv("IRWKV_RELOAD_MODE", mode)
    lora = {**_LORA, "target_modules": ["lm_head"], "use_nora": use_nora}
    model = _tiny_rwkv7s_model(monkeypatch, lora)
    folded = _tiny_rwkv7s_model(monkeypatch, None)
    generator = torch.Generator().manual_seed(42)
    base = torch.randn(256, 128, dtype=torch.bfloat16, generator=generator)
    a = torch.randn(4, 128, generator=generator)
    a[:, 0] *= 1e-6
    b = torch.randn(256, 4, generator=generator)
    normalized = a / (a.norm(dim=0, keepdim=True) + 1e-6) if use_nora else a
    # An identity input exposes every BF16 projection weight through compute_logits.
    hidden = torch.eye(128, dtype=torch.bfloat16)
    config = SimpleNamespace(
        dtype=torch.bfloat16, word_embeddings_untied_by_checkpoint=False
    )
    for target in (model, folded):
        record_metadata_for_reloading(target)
        target.load_weights([("lm_head.weight", base)])
        record_checkpoint_layout(target)
        target.process_weights_after_loading()
    head = model.lm_head
    pointer = head.merged_weight.data_ptr()
    for update in (b, -b):
        expected = (base.float() + 2 * (update @ normalized)).bfloat16()
        start_reload(model)
        model.load_weights([("lm_head.lora_A.weight", a)])
        model.load_weights([("lm_head.lora_B.weight", update)])
        finish_reload(model, config, torch.device("cpu"))
        start_reload(folded)
        folded.load_weights([("lm_head.weight", expected)])
        finish_reload(folded, config, torch.device("cpu"))
        assert head.merged_weight.data_ptr() == pointer
        assert torch.equal(head.weight, base)
        torch.testing.assert_close(head.merged_weight, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            model.compute_logits(hidden), folded.compute_logits(hidden), atol=0, rtol=0
        )
    model.load_weights([("lm_head.lora_B.weight", torch.zeros_like(b))])
    assert head.merged_weight.data_ptr() == pointer
    assert torch.equal(head.merged_weight, base)


@pytest.mark.usefixtures("_single_rank")
@pytest.mark.parametrize("architecture", ["rwkv7", "rwkv7s"])
def test_lora_snapshots_switch_without_replacing_buffers(
    tmp_path, monkeypatch, architecture
) -> None:
    from safetensors.torch import save_file

    from irwkv.lora.request import LoRARequest
    from irwkv.lora.worker_manager import WorkerLoRAManager

    if architecture == "rwkv7s":
        model = _tiny_rwkv7s_model(
            monkeypatch, {**_LORA, "target_modules": ["lm_head"]}
        )
        model.load_weights([("lm_head.weight", torch.zeros_like(model.lm_head.weight))])
        model.process_weights_after_loading()
        merged = model.lm_head.merged_weight
    else:
        model = RwkvForCausalLM(irwkv_config=_tiny_model_irwkv_config(_LORA))
    manager = WorkerLoRAManager(model, max_cpu_loras=1)
    pointers = (
        model.lm_head.lora_A.weight.data_ptr(),
        model.lm_head.lora_B.weight.data_ptr(),
    )
    for index in (1, 2):
        path = tmp_path / str(index)
        path.mkdir()
        (path / "adapter_config.json").write_text(
            json.dumps(
                {
                    "r": 4,
                    "lora_alpha": 8,
                    "target_modules": ["lm_head"],
                    "use_nora": True,
                }
            )
        )
        save_file(
            {
                "base_model.model.lm_head.lora_A.weight": torch.full((4, 128), index),
                "base_model.model.lm_head.lora_B.weight": torch.full((256, 4), index),
            },
            str(path / "adapter_model.safetensors"),
        )
        assert manager.add_adapter(
            LoRARequest("tenant", index, str(path), load_inplace=index == 2)
        )

    for index in (1, 2):
        manager.set_active_adapter(index)
        assert torch.all(model.lm_head.lora_B.weight == index)
        if architecture == "rwkv7s":
            # With rank four, normalized A rounds to 0.5 and the scale is 2.
            assert torch.all(merged == 4 * index)
    assert manager.remove_adapter(1)
    manager.set_active_adapter(None)
    assert not model.lm_head.lora_B.weight.any()
    if architecture == "rwkv7s":
        assert not merged.any()
    assert pointers == (
        model.lm_head.lora_A.weight.data_ptr(),
        model.lm_head.lora_B.weight.data_ptr(),
    )


@pytest.mark.usefixtures("_single_rank")
@pytest.mark.parametrize("mode", ["layerwise", "direct"])
@torch.no_grad()
def test_checkpoint_reload_preserves_runtime_weights(monkeypatch, mode) -> None:
    from irwkv.model_executor.model_loader.reload import layerwise

    monkeypatch.setenv("IRWKV_RELOAD_MODE", mode)
    warning = MagicMock()
    monkeypatch.setattr(layerwise.logger, "warning", warning)
    flash: Any = _fake_flashrwkv2()
    flash.infer_embedding_ln0_forward_varlen = lambda x, weight, bias, eps: (
        torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, eps)
    )
    monkeypatch.setitem(sys.modules, "flashrwkv2", flash)
    model = RwkvForCausalLM(irwkv_config=_tiny_model_irwkv_config(None))
    record_metadata_for_reloading(model)
    weights = {
        name: torch.randn_like(param.T if name.endswith(".mlp.value.weight") else param)
        for name, param in model.named_parameters()
    }
    model.load_weights(weights.items())
    if mode == "direct":
        record_checkpoint_layout(model)
    model.process_weights_after_loading()
    folded_buffer = model.model._embedding_norm_folded_buffer
    pointers = {name: param.data_ptr() for name, param in model.named_parameters()}
    buffer_pointers = {
        name: buf.data_ptr()
        for name, buf in model.named_buffers()
        if "canonical" in name or "layer_zero" in name
    }
    model_config = SimpleNamespace(
        dtype=torch.bfloat16, word_embeddings_untied_by_checkpoint=False
    )

    for _ in range(2):
        weights = {name: torch.randn_like(weight) for name, weight in weights.items()}
        items = list(weights.items())
        start_reload(model)
        split = len(items) // 2
        model.load_weights(items[:split])
        model.load_weights(items[split:])
        finish_reload(model, model_config, torch.device("cpu"))

        assert model.model._embedding_norm_folded_buffer is folded_buffer
        assert folded_buffer.item()
        assert not any(
            call.args == ("%s: Failed to load weights", "RwkvModel")
            for call in warning.call_args_list
        )
        assert {name: p.data_ptr() for name, p in model.named_parameters()} == pointers
        assert {
            name: buf.data_ptr()
            for name, buf in model.named_buffers()
            if "canonical" in name or "layer_zero" in name
        } == buffer_pointers
        expected_embedding = torch.nn.functional.layer_norm(
            weights["model.embed_tokens.weight"],
            (model.config.hidden_size,),
            weights["model.embedding_norm.weight"],
            weights["model.embedding_norm.bias"],
            model.config.layer_norm_epsilon,
        )
        torch.testing.assert_close(model.model.embed_tokens.weight, expected_embedding)
        for index, layer in enumerate(model.model.layers):
            value = weights[f"model.layers.{index}.mlp.value.weight"]
            torch.testing.assert_close(layer.mlp.value.weight, value.T)
            names = ("w1", "a1", "g1", "w2", "a2", "g2")
            if index:
                names += ("v1", "v2")
            for name in names:
                torch.testing.assert_close(
                    getattr(layer.linear_attn, f"{name}_canonical"),
                    weights[f"model.layers.{index}.linear_attn.{name}"].T,
                )

    attention = model.model.layers[1].linear_attn
    unchanged = attention.a0.clone()
    weight = torch.randn_like(attention.w1)
    start_reload(model)
    model.load_weights([("model.layers.1.linear_attn.w1", weight)])
    finish_reload(model, model_config, torch.device("cpu"))
    torch.testing.assert_close(attention.a0, unchanged)
    torch.testing.assert_close(attention.w1_canonical, weight.T)

    # An aborted embedding update must not satisfy the next update's check.
    start_reload(model)
    model.load_weights(
        [("model.embed_tokens.weight", weights["model.embed_tokens.weight"])]
    )
    abort_reload(model)
    assert not weight_update_active()

    start_reload(model)
    model.load_weights(
        [("model.embedding_norm.weight", weights["model.embedding_norm.weight"])]
    )
    with pytest.raises(ValueError, match="unfolded embedding weight"):
        finish_reload(model, model_config, torch.device("cpu"))
    assert not weight_update_active()
    start_reload(model)
    model.load_weights(weights.items())
    finish_reload(model, model_config, torch.device("cpu"))

    torch.testing.assert_close(attention.w1, weights["model.layers.1.linear_attn.w1"])


def _adapter_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {
        key: id(value) if isinstance(value, torch.Tensor) else value
        for key, value in kwargs.items()
        if "lora" in key or "nora" in key
    }


@pytest.mark.usefixtures("_single_rank")
@pytest.mark.parametrize("rwkv_lora", [None, _LORA, {**_LORA, "use_nora": False}])
@pytest.mark.parametrize("num_tokens", [1, 32, 33])
def test_lora_passes_raw_adapters_to_flashrwkv2(
    monkeypatch, rwkv_lora, num_tokens
) -> None:
    from irwkv.model_executor.models.rwkv import _FLASHRWKV2_FP8_APIS

    calls: dict[str, dict[str, Any]] = {}
    hidden = torch.zeros(num_tokens, 128, dtype=torch.bfloat16)
    fp8 = num_tokens != 1
    prepare = "infer_tmix_wkv_prepare_forward_varlen"
    readout = "infer_tmix_readout_forward_varlen"
    if fp8:
        mode = "wfp8e4m3_abf16" if num_tokens == 32 else "wfp8e4m3_afp8e4m3"
        prepare = f"infer_tmix_wkv_prepare_{mode}_forward_varlen"
        readout = f"infer_tmix_readout_{mode}_forward_varlen"

    def record(name: str, result: object):
        def operator(*args, **kwargs):
            calls[name] = kwargs
            return result

        return operator

    module: Any = _fake_flashrwkv2()
    for name in _FLASHRWKV2_FP8_APIS:
        setattr(module, name, record(name, None))
    for name, result in (
        ("infer_tmix_postnorm_tokenshift_forward_varlen", (hidden,) * 7),
        (prepare, (hidden,) * 8),
        ("infer_tmix_wkv7_recurrent_fp32io16_forward_varlen", hidden),
        (readout, hidden),
        ("infer_cmix_forward_varlen", (hidden, hidden)),
        ("infer_head_linear_all_forward_varlen", torch.zeros(1, 256)),
    ):
        setattr(module, name, record(name, result))
    monkeypatch.setitem(sys.modules, "flashrwkv2", module)

    config = _tiny_model_irwkv_config(rwkv_lora)
    config.model_config.quantization = "fp8" if fp8 else None
    model = RwkvForCausalLM(irwkv_config=config)
    layer = model.model.layers[1]
    metadata = SimpleNamespace(
        validated_metadata=None,
        cu_seqlens=torch.tensor([0, num_tokens], dtype=torch.int32),
        state_indices=torch.tensor([0], dtype=torch.int32),
        max_seqlen=num_tokens,
        batch_size=1,
    )
    layer.linear_attn.process_weights_after_loading()
    layer.linear_attn(
        hidden,
        hidden,
        layer.input_layernorm,
        hidden,
        hidden,
        object(),
        metadata,
        torch.float32,
    )
    layer.mlp(hidden, hidden, layer.post_attention_layernorm, hidden, metadata)
    model.compute_logits(hidden)

    adapter_calls = {name: _adapter_kwargs(kwargs) for name, kwargs in calls.items()}
    assert len(adapter_calls) == 6
    assert prepare in calls and readout in calls
    if rwkv_lora is None:
        assert all(not kwargs for kwargs in adapter_calls.values())
        return
    attention, feed_forward = layer.linear_attn, layer.mlp
    assert adapter_calls[prepare] == {
        "receptance_lora_a": id(attention.r_proj.lora_A.weight),
        "receptance_lora_b": id(attention.r_proj.lora_B.weight),
        "receptance_lora_scale": 2.0,
        "receptance_use_nora": rwkv_lora["use_nora"],
    }
    assert adapter_calls[readout] == {
        "output_lora_a": id(attention.o_proj.lora_A.weight),
        "output_lora_b": id(attention.o_proj.lora_B.weight),
        "output_lora_scale": 2.0,
        "output_use_nora": rwkv_lora["use_nora"],
    }
    assert adapter_calls["infer_cmix_forward_varlen"] == {
        "value_lora_a": id(feed_forward.value.lora_A.weight),
        "value_lora_b": id(feed_forward.value.lora_B.weight),
        "value_lora_scale": 2.0,
        "value_use_nora": rwkv_lora["use_nora"],
    }
    assert adapter_calls["infer_head_linear_all_forward_varlen"] == {
        "lora_a": id(model.lm_head.lora_A.weight),
        "lora_b": id(model.lm_head.lora_B.weight),
        "lora_scale": 2.0,
        "use_nora": rwkv_lora["use_nora"],
    }


def test_config_accepts_pipeline_parallel_size_two() -> None:
    irwkv_config = _config()
    irwkv_config.model_config.logprobs_mode = "processed_logprobs"
    irwkv_config.parallel_config.pipeline_parallel_size = 2
    RwkvForCausalLMConfig.verify_and_update_config(irwkv_config)
    assert irwkv_config.model_config.logprobs_mode == "processed_logprobs"
    assert irwkv_config.parallel_config.pipeline_parallel_size == 2


def test_config_uses_eager_cuda_graph_mode_for_diagnostics() -> None:
    irwkv_config = _config()
    irwkv_config.model_config.enforce_eager = True
    RwkvForCausalLMConfig.verify_and_update_config(irwkv_config)
    assert irwkv_config.compilation_config.mode == CompilationMode.NONE
    assert irwkv_config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        ("parallel_config", "tensor_parallel_size", 2, "tensor parallelism"),
        ("hf_config", "head_dtype", "model", "float32 lm_head output"),
        ("model_config", "logprobs_mode", "processed_logits", "processed_logits"),
        ("model_config", "return_sampling_mask", True, "sampling masks"),
        ("model_config", "enable_trace_replay", True, "trace replay"),
    ],
)
def test_config_rejects_unsupported_modes(section, field, value, message) -> None:
    irwkv_config = _config()
    target = (
        irwkv_config.model_config.hf_config
        if section == "hf_config"
        else getattr(irwkv_config, section)
    )
    setattr(target, field, value)
    with pytest.raises(ValueError, match=message):
        RwkvForCausalLMConfig.verify_and_update_config(irwkv_config)


@pytest.mark.parametrize(
    ("model_type", "sampling_params", "message"),
    [
        ("rwkv", SamplingParams(repetition_penalty=1.1), "repetition_penalty"),
        ("qwen2", SamplingParams(penalty_decay=0.9), "penalty_decay"),
    ],
)
def test_sampling_params_verify_rejects_unsupported_rwkv_controls(
    model_type, sampling_params, message
) -> None:
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type=model_type),
        max_logprobs=20,
        get_vocab_size=lambda: 64,
        logits_processors=None,
    )
    with pytest.raises(IRWKVValidationError, match=message):
        sampling_params.verify(model_config, None, None)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_rapid_sampler_preserves_preempted_request_state(device) -> None:
    sampler = object.__new__(RwkvSampler)
    sampler.req_states = SimpleNamespace(req_id_to_index={"request": 1})
    sampler._rapid_sampling_states = torch.arange(
        8, dtype=torch.int8, device=device
    ).view(2, 4)
    sampler._rapid_penalties = torch.arange(
        12, dtype=torch.float32, device=device
    ).view(2, 6)
    sampler._preserved_requests = {}
    sampler._new_requests = []

    if device == "cuda":
        prior_sync_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
    try:
        sampler.preempt_request("request")
        state, penalties = sampler._preserved_requests["request"]
        sampler._rapid_sampling_states[1].zero_()
        sampler._rapid_penalties[1].zero_()
    finally:
        if device == "cuda":
            torch.cuda.set_sync_debug_mode(prior_sync_mode)
    if device == "cuda":
        assert state.is_pinned() and penalties.is_pinned()
    sampler.remove_request("request")
    assert "request" in sampler._preserved_requests

    from irwkv.v1.worker.gpu.model_runner import GPUModelRunner

    sampler.req_states.req_id_to_index.clear()
    sampler.req_states.add_request = lambda **kwargs: (
        sampler.req_states.req_id_to_index.update({kwargs["req_id"]: 0})
    )
    sampler.req_states.apply_staged_writes = lambda: None
    runner = MagicMock(spec=GPUModelRunner)
    runner.speculator = None
    runner.req_states = sampler.req_states
    runner.model_state = SimpleNamespace(
        add_request=lambda idx, data: sampler.stage_request(idx, data.req_id),
        apply_staged_writes=lambda: None,
    )
    runner._remove_request.side_effect = lambda req_id: sampler.remove_request(req_id)
    runner.sampler = None
    runner.block_tables = MagicMock()
    runner.is_last_pp_rank = False
    runner.encoder_cache = None
    request = SimpleNamespace(
        req_id="request",
        prefill_token_ids=[1],
        prompt_len=1,
        sampling_params=None,
        num_computed_tokens=0,
        block_ids=[],
        lora_request=None,
    )
    GPUModelRunner.add_requests(runner, SimpleNamespace(scheduled_new_reqs=[request]))
    runner._remove_request.assert_not_called()
    assert "request" not in sampler._preserved_requests
    assert len(sampler._new_requests) == 1
    req_idx, preserved = sampler._new_requests[0]
    assert req_idx == 0
    assert preserved is not None
    assert preserved[0] is state
    assert preserved[1] is penalties

    writes = SimpleNamespace(apply_staged_writes=lambda: None, copy_to_uva=lambda: None)
    for name in (
        "sampling_states",
        "_logit_bias_state",
        "_bad_words_state",
        "logprob_token_ids_state",
        "thinking_budget_state",
        "_presence_penalty",
        "_frequency_penalty",
        "_penalty_decay",
    ):
        setattr(sampler, name, writes)
    if device == "cuda":
        torch.cuda.set_sync_debug_mode("error")
    try:
        sampler.apply_staged_writes()
    finally:
        if device == "cuda":
            torch.cuda.set_sync_debug_mode(prior_sync_mode)
    restored_state = sampler._rapid_sampling_states[0].cpu()
    restored_penalties = sampler._rapid_penalties[0].cpu()
    assert torch.equal(restored_state, torch.tensor([4, 5, 6, 7], dtype=torch.int8))
    assert torch.equal(
        restored_penalties,
        torch.tensor([6, 7, 8, 9, 10, 11], dtype=torch.float32),
    )
    assert not sampler._rapid_sampling_states[1].any()
    assert not sampler._rapid_penalties[1].any()

    sampler.req_states.req_id_to_index.clear()
    sampler._preserved_requests["request"] = (state, penalties)
    sampler.remove_request("request")
    assert "request" not in sampler._preserved_requests


def _cpu_rapid_sampler(monkeypatch, prefill_lens: list[int]) -> RwkvSampler:
    def counts(sampled, seq_lens, cu_num_logits, slots, prefill_len):
        ready = seq_lens >= prefill_len[slots]
        return sampled * ready, (cu_num_logits.diff() - sampled) * ready

    monkeypatch.setattr(
        "irwkv.v1.worker.gpu.sample.sampler.get_num_sampled_and_rejected", counts
    )
    sampler = object.__new__(RwkvSampler)
    sampler.compute_nans = False
    sampler.return_sampling_mask = False
    sampler.req_states = SimpleNamespace(
        prefill_len=SimpleNamespace(gpu=torch.tensor(prefill_lens, dtype=torch.int32))
    )
    size = len(prefill_lens)
    sampler._needs_logprobs = np.zeros(size, dtype=bool)
    sampler._canonical_sampling = np.zeros(size, dtype=bool)
    sampler.needs_logits_processing = np.zeros(size, dtype=bool)
    for name, dtype in (("_active_rows", np.int64), ("_active_slots", np.int32)):
        buffer = np.empty(size, dtype=dtype)
        setattr(
            sampler,
            name,
            SimpleNamespace(
                np=buffer,
                copy_to_uva=lambda size, buf=buffer: torch.from_numpy(buf[:size]),
            ),
        )
    return sampler


def _graph_sampler(monkeypatch, calls: list[str]) -> tuple[RwkvSampler, Any]:
    graph = object.__new__(_RwkvSamplingGraph)
    graph.hidden_states = torch.empty(4, 3)
    graph.slot_indices = torch.empty(4, dtype=torch.int32)
    graph.presence_penalty = torch.empty(4)
    graph.frequency_penalty = torch.empty(4)
    graph.penalty_decay = torch.empty(4)
    graph.temperature = torch.empty(4)
    graph.top_k = torch.empty(4, dtype=torch.int32)
    graph.top_p = torch.empty(4)
    graph.min_p = torch.empty(4)
    graph.num_active = torch.empty(1, dtype=torch.int32)
    graph.logits = torch.zeros(4, 8)
    graph.sampled = torch.tensor([10, 11, 12, -1], dtype=torch.int32)
    graph.logits_graph = SimpleNamespace(replay=lambda: calls.append("logits"))
    graph.sample_graph = SimpleNamespace(replay=lambda: calls.append("sample"))
    sampler = _cpu_rapid_sampler(monkeypatch, [1, 8, 2, 4])
    sampler._sampling_graphs = {4: graph}
    graph_cu_num_logits = np.full(5, -1, dtype=np.int32)
    sampler._graph_cu_num_logits = SimpleNamespace(
        np=graph_cu_num_logits,
        copy_to_uva=lambda size: torch.from_numpy(graph_cu_num_logits[:size].copy()),
    )
    sampler._presence_penalty = SimpleNamespace(gpu=torch.arange(4).float())
    sampler._frequency_penalty = SimpleNamespace(gpu=torch.arange(4).float() + 4)
    sampler._penalty_decay = SimpleNamespace(gpu=torch.arange(4).float() + 8)
    sampler.sampling_states = SimpleNamespace(
        min_p=SimpleNamespace(gpu=torch.tensor([0.0, 0.1, 0.2, 0.3])),
        temperature=SimpleNamespace(gpu=torch.arange(4).float() + 12),
        top_k=SimpleNamespace(gpu=torch.arange(4, dtype=torch.int32) + 16),
        top_p=SimpleNamespace(gpu=torch.arange(4).float() + 20),
    )
    return sampler, graph


def _graph_input_batch(num_computed_prefill_tokens: list[int]) -> Any:
    scheduled = np.array([1, 2, 1, 1], dtype=np.int32)
    computed = np.array(num_computed_prefill_tokens, dtype=np.int32)
    return SimpleNamespace(
        req_ids=["a", "b", "c", "d"],
        num_reqs=4,
        idx_mapping_np=np.array([2, 1, 3, 0]),
        idx_mapping=torch.tensor([2, 1, 3, 0]),
        num_computed_prefill_tokens_np=computed,
        num_scheduled_tokens=scheduled,
        prefill_len_np=np.array([2, 8, 4, 1]),
        seq_lens=torch.from_numpy(computed + scheduled),
        cu_num_logits=torch.arange(5, dtype=torch.int32),
    )


def test_rapid_sampler_graph_compacts_completed_prefills(monkeypatch) -> None:
    calls: list[Any] = []
    sampler, graph = _graph_sampler(monkeypatch, calls)
    input_batch = _graph_input_batch([1, 2, 3, 0])
    hidden_states = torch.arange(12, dtype=torch.bfloat16).view(4, 3)

    output = sampler.sample_hidden_states(hidden_states, input_batch, None)

    assert output is not None
    assert torch.equal(output.sampled_token_ids[:, 0], torch.tensor([10, 0, 11, 12]))
    assert output.num_sampled.tolist() == [1, 0, 1, 1]
    assert not output.num_rejected.any()
    assert calls == ["logits", "sample"]
    assert graph.num_active.item() == 3
    assert torch.equal(graph.hidden_states[:3], hidden_states[[0, 2, 3]])
    assert torch.equal(graph.slot_indices[:3], torch.tensor([2, 3, 0]))
    assert torch.equal(graph.presence_penalty[:3], torch.tensor([2.0, 3.0, 0.0]))
    assert torch.equal(graph.top_k[:3], torch.tensor([18, 19, 16]))
    assert torch.equal(graph.min_p[:3], torch.tensor([0.2, 0.3, 0.0]))


def _grammar_worker(calls: list[Any]) -> Any:
    def apply_grammar_bitmask(logits, input_batch, req_ids, bitmask) -> None:
        cu_num_logits = input_batch.cu_num_logits.tolist()
        assert cu_num_logits == input_batch.cu_num_logits_np.tolist()
        calls.append(("grammar", logits, cu_num_logits, bitmask))

    return SimpleNamespace(apply_grammar_bitmask=apply_grammar_bitmask)


@pytest.mark.parametrize(
    ("num_computed_prefill_tokens", "cu_num_logits"),
    [
        # Every request samples: one graph row per batch row.
        ([1, 6, 3, 0], [0, 1, 2, 3, 4]),
        # Request "b" is mid-prefill and has no graph row, so "c" and "d"
        # shift up one row.
        ([1, 2, 3, 0], [0, 1, 1, 2, 3]),
    ],
)
def test_rapid_sampler_graph_masks_grammar_between_logits_and_sampling(
    monkeypatch, num_computed_prefill_tokens: list[int], cu_num_logits: list[int]
) -> None:
    """The bitmask is applied between the logits and sampling replays, with
    ``cu_num_logits`` as full cumulative offsets into the compacted graph rows,
    including in mixed prefill batches."""
    calls: list[Any] = []
    sampler, graph = _graph_sampler(monkeypatch, calls)
    input_batch = _graph_input_batch(num_computed_prefill_tokens)
    bitmask = np.zeros((3, 1), dtype=np.int32)
    grammar_output = SimpleNamespace(
        structured_output_request_ids=["a", "c", "d"], grammar_bitmask=bitmask
    )

    output = sampler.sample_hidden_states(
        torch.zeros(4, 3), input_batch, grammar_output, _grammar_worker(calls)
    )

    assert output is not None
    assert output.num_sampled.tolist() == np.diff(cu_num_logits).tolist()
    assert calls == [
        "logits",
        ("grammar", graph.logits, cu_num_logits, bitmask),
        "sample",
    ]
    assert torch.equal(input_batch.cu_num_logits, torch.tensor([0, 1, 2, 3, 4]))


@pytest.mark.parametrize("factory", [SamplingParams, SamplingParams.from_optional])
def test_penalty_decay_preserves_positional_sampling_arguments(factory) -> None:
    params = factory(1, 0.0, 0.0, 1.0, 0.5)
    assert params.temperature == 0.5
    assert params.penalty_decay == 1.0
    assert factory(penalty_decay=0.9).penalty_decay == 0.9


@pytest.mark.parametrize("model_type", ["rwkv", "rwkv7s", "qwen2"])
def test_rwkv_generation_defaults_do_not_leak_to_other_models(model_type) -> None:
    model_config = SimpleNamespace(
        generation_config="irwkv",
        override_generation_config={"stop_strings": ["END"], "penalty_decay": 0.9},
        hf_config=SimpleNamespace(model_type=model_type),
    )
    expected = (
        {"stop": ["END"], "penalty_decay": 0.9}
        if model_type in ("rwkv", "rwkv7s")
        else {}
    )
    assert ModelConfig.get_diff_sampling_param(model_config) == expected


def test_rapid_sampler_rejects_loaded_custom_processors() -> None:
    sampler = SimpleNamespace(logits_processors=[object() for _ in range(4)])
    with pytest.raises(ValueError, match="custom logits processors"):
        RwkvSampler(sampler, torch.nn.Identity(), capture_graphs=False)


@pytest.mark.parametrize("mixed_prefill", [False, True])
def test_rapid_sampler_forwards_controls_and_preserves_raw_logits(
    monkeypatch,
    mixed_prefill,
) -> None:
    from irwkv.v1.outputs import LogprobsTensors
    from irwkv.v1.worker.gpu.input_batch import InputBatch, InputBuffers

    sampler = _cpu_rapid_sampler(monkeypatch, [2 if mixed_prefill else 1, 1])
    sampler.logprobs_mode = "raw_logprobs"
    sampler._needs_logprobs.fill(True)
    sampler.logprob_token_ids_state = SimpleNamespace(max_num_token_ids=lambda slots: 0)
    values = SimpleNamespace(gpu=torch.ones(2))
    sampler._presence_penalty = sampler._frequency_penalty = values
    sampler._penalty_decay = values
    sampler.sampling_states = SimpleNamespace(
        max_num_logprobs=lambda slots: 0,
        temperature=values,
        top_k=values,
        top_p=values,
        min_p=SimpleNamespace(gpu=torch.tensor([0.0, 1.0])),
    )
    sampler.needs_logits_processing[1] = mixed_prefill
    sampler._logit_bias_state = SimpleNamespace(
        apply=lambda logits, ctx: logits.add_(torch.tensor([0.0, 0.125, 0.0, 0.0]))
    )
    sampler._bad_words_state = SimpleNamespace(apply=lambda logits, ctx: logits)
    sampler.thinking_budget_state = SimpleNamespace(apply=lambda logits, ctx: None)
    sampler._rapid_penalties = torch.zeros(2, 4)
    sampler._rapid_sampling_states = torch.zeros(2, 2)
    batch = InputBatch.make_dummy(2, 2, InputBuffers(2, 2, torch.device("cpu")))
    batch.idx_mapping_np[:] = [1, 0]
    batch.idx_mapping.copy_(torch.from_numpy(batch.idx_mapping_np))
    batch.prefill_len_np[:] = sampler.req_states.prefill_len.gpu[
        batch.idx_mapping
    ].numpy()
    logits = torch.tensor([[1.0, -0.25, 0.5, -torch.inf], [2.0, 4.0, 1.0, -torch.inf]])
    raw = logits.clone()

    def sample(active_logits, penalties, states, active_slots, **kwargs):
        assert active_slots.tolist() == ([1] if mixed_prefill else [1, 0])
        if mixed_prefill:
            expected = torch.tensor([[1.0, -0.125, 0.5, -torch.inf]])
            torch.testing.assert_close(active_logits, expected, rtol=0, atol=0)
        else:
            assert active_logits is sampler.sample.call_args.args[0]
        assert kwargs["min_p"].tolist() == ([1.0] if mixed_prefill else [1.0, 0.0])
        assert kwargs["return_processed_logprobs"] is False
        return torch.ones(len(active_logits), dtype=torch.int32)

    def scores(returned, num_logprobs, sampled, **kwargs):
        assert returned is sampler.sample.call_args.args[0]
        assert returned.data_ptr() == logits.data_ptr()
        assert num_logprobs == 0
        assert not kwargs["already_normalized"]
        ids = sampled[:, None]
        ranks = (returned >= returned.gather(1, ids)).sum(1)
        return LogprobsTensors(ids, returned.log_softmax(-1).gather(1, ids), ranks)

    monkeypatch.setattr(
        "irwkv.v1.worker.gpu.model_states.rwkv.compute_topk_scores", scores
    )
    sampler._sample = sample
    sampler.sample = MagicMock(wraps=sampler.sample)
    output = sampler(logits, batch)
    expected = [1, 0 if mixed_prefill else 1]
    assert output.sampled_token_ids[:, 0].tolist() == expected
    assert output.num_sampled.tolist() == expected
    assert not output.num_rejected.any()
    torch.testing.assert_close(logits, raw, rtol=0, atol=0)
    assert output.logprobs_tensors is not None
    expected_scores = raw.log_softmax(-1)[:, 1]
    if mixed_prefill:
        expected_scores[1] = -torch.inf
    torch.testing.assert_close(
        output.logprobs_tensors.logprobs[:, 0], expected_scores, rtol=0, atol=0
    )


def _cuda_rapid_sampler(logprobs_mode, params, prefill_lens, model=None):
    from irwkv.v1.worker.gpu.sample.sampler import Sampler
    from irwkv.v1.worker.gpu.states import RequestState

    device = torch.device("cuda")
    vocab_size = 256
    req_states = RequestState(2, 8, 2, vocab_size, device)
    sampler = RwkvSampler(
        Sampler(
            SimpleNamespace(reasoning_config=None, speculative_config=None),
            2,
            vocab_size,
            device,
            req_states,
            logprobs_mode=logprobs_mode,
        ),
        model,
        capture_graphs=model is not None,
    )
    slots_np = np.array([1, 0])
    slots = torch.as_tensor(slots_np, device=device)
    offsets = torch.arange(3, dtype=torch.int32, device=device)
    for slot, sampling_params, length in zip(
        slots_np, params, prefill_lens, strict=True
    ):
        req_states.prefill_len.np[slot] = length
        sampler.add_request(slot, sampling_params)
        sampler.stage_request(slot, str(slot))
    req_states.prefill_len.copy_to_uva()
    sampler.apply_staged_writes()

    return sampler, SimpleNamespace(
        num_reqs=2,
        idx_mapping_np=slots_np,
        idx_mapping=slots,
        expanded_idx_mapping=slots,
        expanded_local_pos=torch.zeros_like(slots),
        logits_indices=torch.arange(2, device=device),
        positions=torch.zeros_like(slots),
        input_ids=torch.zeros_like(slots),
        cu_num_logits=offsets,
        cu_num_logits_np=np.arange(3, dtype=np.int32),
        seq_lens=torch.ones(2, dtype=torch.int32, device=device),
        seq_lens_cpu_upper_bound=torch.ones(2),
        num_computed_prefill_tokens_np=np.zeros(2),
        num_scheduled_tokens=np.ones(2),
        prefill_len_np=np.array(prefill_lens),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires FlashRWKV2 CUDA")
@pytest.mark.parametrize(
    ("mode", "prefill_lens"),
    [
        ("processed_logprobs", (1, 1)),
        ("processed_logprobs", (1, 2)),
        ("processed_logprobs", (2, 2)),
        ("raw_logprobs", (1, 1)),
        ("raw_logits", (1, 1)),
    ],
)
def test_rapid_sampler_reports_requested_scores(mode, prefill_lens) -> None:
    stochastic = SamplingParams(
        temperature=0.5,
        top_k=3,
        top_p=0.7,
        min_p=0.2,
        seed=13,
        presence_penalty=0.4,
        frequency_penalty=0.3,
        penalty_decay=0.8,
        logprobs=2,
    )
    greedy = SamplingParams(
        temperature=0,
        min_p=1,
        frequency_penalty=0.7,
        logprob_token_ids=[2, 1, 0, 4],
    )
    sampler, batch = _cuda_rapid_sampler(mode, (stochastic, greedy), prefill_lens)
    penalties = sampler._rapid_penalties
    penalties[1, 0] = 0.5
    penalties[0, 2] = 2.0
    logits = torch.full_like(penalties, -torch.inf)
    logits[0, :4] = (
        torch.tensor([8.0, 4.0, 2.0, 1.0], device=logits.device).log() * 0.5
        + penalties[1, :4]
    )
    logits[1, :3] = torch.tensor([1.0, 3.0, 4.0], device=logits.device)
    raw_logits = logits.clone()
    states_before = sampler._rapid_sampling_states.clone()
    penalties_before = penalties.clone()
    if mode == "processed_logprobs":
        expected = torch.full_like(logits, -torch.inf)
        # Min-p leaves weights [8, 4, 2]. Nucleus sampling retains 70% of
        # their mass, including only 1.8 of token 1's weight of 4.
        expected[0, :2] = torch.tensor([8 / 9.8, 1.8 / 9.8], device=logits.device).log()
        expected[1] = (raw_logits[1] - penalties[0]).log_softmax(dim=-1)
    elif mode == "raw_logprobs":
        expected = raw_logits.log_softmax(dim=-1)
    else:
        expected = raw_logits

    output = sampler(logits, batch)
    torch.testing.assert_close(logits, raw_logits)
    active = [length == 1 for length in prefill_lens]
    assert output.num_sampled.tolist() == active
    assert not output.num_rejected.any()
    for row, slot in enumerate(batch.idx_mapping_np):
        if not active[row]:
            assert output.sampled_token_ids[row, 0] == 0
            assert torch.equal(
                sampler._rapid_sampling_states[slot], states_before[slot]
            )
            assert torch.equal(penalties[slot], penalties_before[slot])

    scores = output.logprobs_tensors
    if not any(active):
        assert scores is None
        return

    assert scores is not None
    # Only a sampling request contributes its top-k or custom IDs to the width.
    width = 5 if active[1] else 3
    assert scores.logprobs.shape == scores.logprob_token_ids.shape == (2, width)
    for row, ready in enumerate(active):
        if not ready:
            assert torch.isneginf(scores.logprobs[row]).all()
            assert not scores.logprob_token_ids[row].any()
            assert scores.selected_token_ranks[row] == 0
            continue
        selected = output.sampled_token_ids[row, 0].item()
        assert selected in (0, 1) if row == 0 else selected == 1
        token_ids = [selected, 0, 1] if row == 0 else [selected, 2, 1, 0, 4]
        count = len(token_ids)
        assert scores.logprob_token_ids[row].tolist() == token_ids + [0] * (
            width - count
        )
        torch.testing.assert_close(
            scores.logprobs[row, :count],
            expected[row, token_ids],
            rtol=1e-5,
            atol=1e-5,
        )
        assert torch.isneginf(scores.logprobs[row, count:]).all()
        assert (
            scores.selected_token_ranks[row]
            == (expected[row] >= expected[row, selected]).sum()
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires FlashRWKV2 CUDA")
def test_rapid_sampler_graph_replays_native_min_p_without_logprobs() -> None:
    model = SimpleNamespace(
        lm_head=SimpleNamespace(weight=torch.empty(256, 256)),
        compute_logits=lambda hidden: hidden.float(),
    )
    params = SamplingParams(min_p=1.0, seed=13)
    sampler, batch = _cuda_rapid_sampler(
        "processed_logprobs", (params, params), (1, 1), model=model
    )
    logits = torch.zeros(2, 256, dtype=torch.bfloat16, device="cuda")
    logits[:, 0] = 1.0

    output = sampler.sample_hidden_states(logits, batch, None)
    assert output is not None
    assert output.logprobs_tensors is None
    assert output.sampled_token_ids[:, 0].tolist() == [0, 0]

    sampler.add_request(1, SamplingParams(min_p=0.0, seed=13))
    sampler.apply_staged_writes()
    output = sampler.sample_hidden_states(logits, batch, None)
    assert output is not None
    assert output.logprobs_tensors is None
    assert output.sampled_token_ids[0, 0] != 0
    assert output.sampled_token_ids[1, 0] == 0


def test_config_accepts_async_scheduling() -> None:
    irwkv_config = _config()
    irwkv_config.scheduler_config.async_scheduling = True
    RwkvForCausalLMConfig.verify_and_update_config(irwkv_config)
    assert irwkv_config.scheduler_config.async_scheduling


@pytest.mark.skipif(
    not os.environ.get("IRWKV_RWKV_TEST_MODEL"),
    reason="IRWKV_RWKV_TEST_MODEL must point to a local RWKV checkpoint",
)
def test_real_model_completions_with_min_p() -> None:
    import httpx

    from tests.utils import RemoteOpenAIServer

    args = [
        "--served-model-name",
        "rwkv",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        "4",
        "--gpu-memory-utilization",
        "0.6",
        "--compilation-config",
        '{"cudagraph_capture_sizes":[1,2,4]}',
    ]
    with (
        RemoteOpenAIServer(
            os.environ["IRWKV_RWKV_TEST_MODEL"], args, max_wait_seconds=300
        ) as server,
        httpx.Client(base_url=server.url_root, timeout=120) as client,
    ):
        request = {
            "model": "rwkv",
            "prompt": "The capital of France is",
            "temperature": 0.1,
            "top_p": 1.0,
            "top_k": 50,
            "max_tokens": 8,
            "return_token_ids": True,
            "ignore_eos": True,
            "seed": 42,
        }

        def complete(**overrides):
            response = client.post("/v1/completions", json=request | overrides)
            assert response.status_code == 200, response.text
            return response.json()["choices"][0]["token_ids"]

        assert len(complete(min_p=0)) == 8
        assert len(complete(min_p=0.01)) == 8
        greedy = complete(temperature=0, min_p=0)
        assert len(greedy) == 8
        assert complete(min_p=1) == greedy
        assert complete(min_p=1, logprobs=1) == greedy


@pytest.mark.skipif(
    not os.environ.get("IRWKV_RWKV_TEST_MODEL"),
    reason="IRWKV_RWKV_TEST_MODEL must point to a local RWKV checkpoint",
)
@pytest.mark.parametrize(
    (
        "use_nora",
        "pipeline_parallel_size",
        "data_parallel_size",
        "enable_prefix_caching",
    ),
    [
        pytest.param(True, 2, 1, True, id="True-pp2-True"),
        pytest.param(False, 1, 2, True, id="False-dp2-True"),
        pytest.param(False, 1, 1, False, id="False-single-False"),
    ],
)
@pytest.mark.asyncio
async def test_real_model_lora_tenant_isolation(
    tmp_path,
    enable_prefix_caching: bool,
    pipeline_parallel_size: int,
    data_parallel_size: int,
    use_nora: bool,
) -> None:
    from shutil import copyfile

    import httpx
    from safetensors.torch import save_file

    from tests.utils import RemoteOpenAIServer

    if (
        max(pipeline_parallel_size, data_parallel_size) > 1
        and torch.accelerator.device_count() < 2
    ):
        pytest.skip("PP2 and DP2 require two GPUs")

    model_path = os.environ["IRWKV_RWKV_TEST_MODEL"]
    with open(os.path.join(model_path, "config.json")) as file:
        config = json.load(file)
    hidden_size, vocab_size = config["hidden_size"], config["vocab_size"]
    generator = torch.Generator().manual_seed(123)
    a_head = torch.randn((4, hidden_size), generator=generator)
    a_receptance = torch.randn((4, hidden_size), generator=generator)
    paths = []
    for direction in (1, -1):
        path = tmp_path / str(direction)
        path.mkdir()
        (path / "adapter_config.json").write_text(
            json.dumps(
                {
                    "r": 4,
                    "lora_alpha": 4,
                    "target_modules": ["r_proj", "lm_head"],
                    "use_nora": use_nora,
                }
            )
        )
        b_head = torch.zeros((vocab_size, 4))
        b_head[42, 0], b_head[43, 0] = 10000 * direction, -10000 * direction
        receptance = "base_model.model.model.layers.0.linear_attn.r_proj"
        save_file(
            {
                "base_model.model.lm_head.lora_A.weight": a_head,
                "base_model.model.lm_head.lora_B.weight": b_head,
                f"{receptance}.lora_A.weight": a_receptance,
                f"{receptance}.lora_B.weight": torch.full(
                    (hidden_size, 4), 0.001 * direction
                ),
            },
            str(path / "adapter_model.safetensors"),
        )
        paths.append(path)

    args = [
        "--served-model-name",
        "base",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "512",
        "--max-num-batched-tokens",
        "128",
        "--max-num-seqs",
        "4",
        "--pipeline-parallel-size",
        str(pipeline_parallel_size),
        "--data-parallel-size",
        str(data_parallel_size),
        "--api-server-count",
        "1",
        "--max-cpu-loras",
        "2",
        "--gpu-memory-utilization",
        "0.25",
        "--num-gpu-blocks-override",
        "64",
        "--block-size",
        "32",
        "--mamba-ssm-cache-dtype",
        "float32",
        "--enable-prefix-caching"
        if enable_prefix_caching
        else "--no-enable-prefix-caching",
        "--enable-chunked-prefill",
        "--compilation-config",
        '{"cudagraph_capture_sizes":[1,2,4]}',
    ]
    overrides = {
        "rwkv_lora": {
            "r": 4,
            "lora_alpha": 4,
            "use_nora": use_nora,
            "target_modules": ["r_proj", "lm_head"],
        }
    }
    with RemoteOpenAIServer(
        model_path,
        args,
        env_dict={"IRWKV_ALLOW_RUNTIME_LORA_UPDATING": "1"},
        override_hf_configs=overrides,
        max_wait_seconds=300,
    ) as server:
        async with httpx.AsyncClient(base_url=server.url_root, timeout=120) as client:

            async def load(name: str, path, inplace: bool = False):
                response = await client.post(
                    "/v1/load_lora_adapter",
                    json={
                        "lora_name": name,
                        "lora_path": str(path),
                        "load_inplace": inplace,
                    },
                )
                assert response.status_code == 200, response.text

            async def generate(name: str, max_tokens: int = 4):
                response = await client.post(
                    "/v1/completions",
                    json={
                        "model": name,
                        "prompt": list(range(1, 74)),
                        "max_tokens": max_tokens,
                        "temperature": 0,
                        "logprobs": 1,
                        "return_token_ids": True,
                        "ignore_eos": True,
                        "session_id": name,
                    },
                )
                assert response.status_code == 200, response.text
                return response.json()["choices"][0]["token_ids"]

            if pipeline_parallel_size == 2:
                response = await client.post(
                    "/v1/load_lora_adapter",
                    json={
                        "lora_name": "tenant-a",
                        "lora_path": str(tmp_path / "absent"),
                    },
                )
                assert response.status_code == 404, response.text

            await load("tenant-a", paths[0])
            await load("tenant-b", paths[1])
            baseline = await generate("base")
            first = await generate("tenant-a")
            second = await generate("tenant-b")
            assert first != second
            mixed = await asyncio.gather(
                *(
                    generate(name)
                    for name in ("tenant-a", "tenant-b", "base", "tenant-a", "tenant-b")
                )
            )
            assert mixed == [first, second, baseline, first, second]
            expected_stream = await generate("tenant-a", max_tokens=256)
            async with client.stream(
                "POST",
                "/v1/completions",
                json={
                    "model": "tenant-a",
                    "prompt": list(range(1, 74)),
                    "max_tokens": 256,
                    "temperature": 0,
                    "return_token_ids": True,
                    "ignore_eos": True,
                    "stream": True,
                    "session_id": "tenant-a",
                },
            ) as response:
                assert response.status_code == 200
                stream_tokens: list[int] = []
                reloaded = False
                async for line in response.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    choice = json.loads(line[6:])["choices"][0]
                    stream_tokens.extend(choice["token_ids"] or [])
                    if stream_tokens and not reloaded:
                        assert choice["finish_reason"] is None
                        copyfile(
                            paths[1] / "adapter_model.safetensors",
                            paths[0] / "adapter_model.safetensors",
                        )
                        await load("tenant-a", paths[0], inplace=True)
                        reloaded = True
                assert reloaded
                assert stream_tokens == expected_stream
            assert await generate("tenant-a") == second
            response = await client.post(
                "/v1/unload_lora_adapter", json={"lora_name": "tenant-a"}
            )
            assert response.status_code == 200
            response = await client.post(
                "/v1/completions",
                json={
                    "model": "tenant-a",
                    "prompt": [1, 2],
                    "max_tokens": 1,
                },
            )
            assert response.status_code == 404
            assert await generate("tenant-b") == second
            assert await generate("base") == baseline


@pytest.mark.skipif(
    not os.environ.get("IRWKV_RWKV_TEST_MODEL"),
    reason="IRWKV_RWKV_TEST_MODEL must point to a local RWKV checkpoint",
)
@pytest.mark.parametrize(
    ("prefix_caching", "prefix_match_unit"),
    [(False, None), (True, None), (True, 32), (True, 8)],
)
@pytest.mark.parametrize("state_dtype", ["float32", "float16"])
@pytest.mark.parametrize("temperature", [0.0, 0.8])
def test_real_model_batching_preserves_tokens_and_logprobs(
    irwkv_runner, prefix_caching, prefix_match_unit, state_dtype, temperature
) -> None:
    """Each state mode agrees across prefill, batching and graph execution."""
    model_path = os.environ["IRWKV_RWKV_TEST_MODEL"]
    params = SamplingParams(
        temperature=temperature,
        top_k=1 if temperature == 0 else 20,
        seed=20261026,
        max_tokens=4,
        ignore_eos=True,
        logprobs=3,
        presence_penalty=0,
        frequency_penalty=0,
        penalty_decay=1,
        detokenize=False,
    )
    prompt_token_ids = list(range(1, 74))
    prompt = {"prompt_token_ids": prompt_token_ids}
    sampling_only = params.clone()
    sampling_only.logprobs = None
    reference = None
    for enforce_eager, token_budget in ((True, 128), (False, 32)):
        with irwkv_runner(
            model_path,
            dtype="bfloat16",
            quantization="none",
            max_model_len=128,
            max_num_batched_tokens=token_budget,
            max_num_seqs=4,
            gpu_memory_utilization=0.8,
            num_gpu_blocks_override=64,
            block_size=32,
            mamba_ssm_cache_dtype=(
                "auto"
                if state_dtype == "float16" and not enforce_eager
                else state_dtype
            ),
            enable_chunked_prefill=True,
            enable_prefix_caching=prefix_caching,
            prefix_match_unit=prefix_match_unit,
            enforce_eager=enforce_eager,
            compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32]},
        ) as runner:
            cold = runner.llm.generate([prompt], params)[0]
            hit = runner.llm.generate(
                [{"prompt_token_ids": [7, 8, 9]}, prompt], params
            )[1]
            assert cold.num_cached_tokens == 0
            # The last prompt token is always recomputed to produce logits.
            max_hit = len(prompt_token_ids) - 1
            hit_unit = prefix_match_unit or 32
            expected_hit = max_hit // hit_unit * hit_unit if prefix_caching else 0
            assert hit.num_cached_tokens == expected_hit
            single, mixed = cold.outputs[0], hit.outputs[0]
            # Without logprobs the graph run uses the separate head/sampling graphs.
            sampled = runner.llm.generate([prompt], sampling_only)[0].outputs[0]
            assert sampled.token_ids == single.token_ids
        assert len(single.token_ids) == 4
        assert mixed.token_ids == single.token_ids
        assert mixed.logprobs == single.logprobs
        if reference is not None:
            assert single.token_ids == reference.token_ids
            assert single.logprobs == reference.logprobs
        reference = single


@pytest.mark.skipif(
    not os.environ.get("IRWKV_RWKV_TEST_MODEL"),
    reason="IRWKV_RWKV_TEST_MODEL must point to a local RWKV checkpoint",
)
@pytest.mark.parametrize("backend", ["nccl", "ipc"])
@pytest.mark.parametrize("quantization", ["none", "fp8"])
def test_real_model_native_weight_reload(
    irwkv_runner, monkeypatch, backend, quantization
) -> None:
    """Two changed checkpoints update captured graphs after cache reset."""
    from safetensors import safe_open

    from irwkv.distributed.weight_transfer import (
        ParamMeta,
        WeightSource,
        WeightTransferTrainerFactory,
    )
    from irwkv.distributed.weight_transfer.clients import _json_safe_update_payload
    from irwkv.distributed.weight_transfer.ipc_engine import IPCTrainerInitInfo
    from irwkv.distributed.weight_transfer.nccl_engine import NCCLTrainerInitInfo
    from irwkv.utils.network_utils import get_open_port

    if backend == "nccl" and torch.accelerator.device_count() < 2:
        pytest.skip("NCCL weight transfer requires two GPUs")
    monkeypatch.setenv("IRWKV_ALLOW_INSECURE_SERIALIZATION", "1")
    model_path = os.environ["IRWKV_RWKV_TEST_MODEL"]
    files = sorted(
        os.path.join(model_path, name)
        for name in os.listdir(model_path)
        if name.endswith(".safetensors")
    )

    class CheckpointSource(WeightSource):
        round_id = 0

        def prequantized(self, name):
            return (
                quantization == "fp8"
                and self.round_id == 2
                and name.endswith(
                    tuple(f".linear_attn.{proj}_proj.weight" for proj in "rkvo")
                )
            )

        def metadata(self):
            result = []
            for path in files:
                with safe_open(path, framework="pt", device="cpu") as f:
                    for name in f.keys():  # noqa: SIM118
                        tensor = f.get_tensor(name)
                        shape = tuple(tensor.shape)
                        if self.prequantized(name):
                            result.append(ParamMeta(name, torch.float8_e4m3fn, shape))
                            result.append(
                                ParamMeta(f"{name}_scale", torch.float32, shape[:-1])
                            )
                        else:
                            result.append(ParamMeta(name, tensor.dtype, shape))
            return result

        def __iter__(self):
            for path in files:
                with safe_open(path, framework="pt", device="cpu") as f:
                    for name in f.keys():  # noqa: SIM118
                        tensor = f.get_tensor(name).to("cuda")
                        if name == "lm_head.weight":
                            tensor = tensor * (-1 if self.round_id == 1 else 0.5)
                        elif name in {
                            "model.embedding_norm.weight",
                            "model.layers.1.linear_attn.w1",
                            "model.layers.1.mlp.value.weight",
                            "model.layers.1.linear_attn.r_proj.weight",
                        }:
                            tensor = tensor * (0.75 if self.round_id == 1 else 0.5)
                        if self.prequantized(name):
                            tensor = tensor.float()
                            scale = tensor.abs().amax(-1).clamp_min_(1e-12) / 448.0
                            yield (
                                name,
                                (tensor / scale[:, None])
                                .clamp_(-448.0, 448.0)
                                .to(torch.float8_e4m3fn),
                            )
                            yield f"{name}_scale", scale
                            continue
                        yield name, tensor

    class Client:
        def __init__(self, llm):
            self.llm = llm

        def init_weight_transfer_engine(self, init_info):
            self.llm.collective_rpc(
                "init_weight_transfer_engine",
                timeout=600,
                kwargs={"init_info": init_info},
            )

        def start_weight_update(self):
            self.llm.collective_rpc("start_weight_update", timeout=600)

        def update_weights(self, update_info):
            self.llm.collective_rpc(
                "update_weights",
                timeout=600,
                kwargs={"update_info": _json_safe_update_payload(update_info)},
            )

        def finish_weight_update(self, weight_version=None):
            self.llm.collective_rpc("finish_weight_update", timeout=600)

    def snapshot(worker):
        model = worker.model_runner.get_model()
        layer = model.model.layers[1]
        manager = worker.model_runner.cudagraph_manager
        sampler = worker.model_runner.model_state._sampler
        importer = getattr(worker.weight_transfer_engine, "_packed_importer", None)
        scale = getattr(layer.linear_attn.r_proj, "weight_scale", None)
        return {
            "pointers": (
                model.model.embed_tokens.weight.data_ptr(),
                model.lm_head.weight.data_ptr(),
                layer.mlp.value.weight.data_ptr(),
                layer.linear_attn.w1_canonical.data_ptr(),
                layer.linear_attn.r_proj.weight.data_ptr(),
                scale.data_ptr() if scale is not None else None,
            ),
            "graph_ids": tuple(id(graph) for graph in manager.graphs.values()),
            "sampler_graph_ids": tuple(
                id(graph) for graph in sampler._sampling_graphs.values()
            ),
            "canonical_equal": torch.equal(
                layer.linear_attn.w1_canonical, layer.linear_attn.w1.T
            ),
            "w1_sum": layer.linear_attn.w1.float().abs().sum().item(),
            "value_sum": layer.mlp.value.weight.float().abs().sum().item(),
            "scale_sum": scale.sum().item() if scale is not None else None,
            "embedding": model.model.embed_tokens.weight[1, :16].float().tolist(),
            "ipc_released": importer is None or importer._entry is None,
        }

    def set_graph_enabled(worker, enabled):
        worker.model_runner.cudagraph_manager._graphs_captured = enabled

    params = SamplingParams(
        temperature=0,
        top_k=1,
        max_tokens=4,
        ignore_eos=True,
        logprobs=1,
        presence_penalty=0,
        frequency_penalty=0,
        penalty_decay=1,
        detokenize=False,
    )
    fast_params = params.clone()
    fast_params.logprobs = None
    prompt = {"prompt_token_ids": list(range(1, 74))}
    with irwkv_runner(
        model_path,
        dtype="bfloat16",
        quantization=quantization,
        max_model_len=128,
        max_num_batched_tokens=128,
        max_num_seqs=4,
        gpu_memory_utilization=0.25,
        num_gpu_blocks_override=64,
        block_size=32,
        mamba_ssm_cache_dtype="float32",
        enable_prefix_caching=True,
        compilation_config={"cudagraph_capture_sizes": [1, 2, 4]},
        weight_transfer_config={"backend": backend},
    ) as runner:
        llm = runner.llm
        baseline = llm.generate([prompt], params, use_tqdm=False)[0]
        assert llm.generate([prompt], params, use_tqdm=False)[0].num_cached_tokens > 0
        before = llm.collective_rpc(snapshot)[0]
        assert before["graph_ids"] and before["sampler_graph_ids"]
        torch.accelerator.set_device_index(1 if backend == "nccl" else 0)
        source = CheckpointSource()
        if backend == "nccl":
            info = NCCLTrainerInitInfo(
                rank=0,
                master_address="127.0.0.1",
                master_port=get_open_port(),
                world_size=2,
                packed_buffer_size_bytes=512 * 1024**2,
            )
        else:
            info = IPCTrainerInitInfo(
                rank=0, packed=True, packed_buffer_size_bytes=512 * 1024**2
            )
        trainer = WeightTransferTrainerFactory.trainer_init(
            info, client=Client(llm), source=source
        )
        try:
            previous = baseline
            for round_id in (1, 2):
                source.round_id = round_id
                trainer.send_weights()
                after = llm.collective_rpc(snapshot)[0]
                assert after["pointers"] == before["pointers"]
                assert after["graph_ids"] == before["graph_ids"]
                assert after["sampler_graph_ids"] == before["sampler_graph_ids"]
                assert after["canonical_equal"] and after["ipc_released"]
                scale = 0.75 if round_id == 1 else 0.5
                assert after["w1_sum"] == pytest.approx(
                    before["w1_sum"] * scale, rel=1e-4
                )
                assert after["value_sum"] == pytest.approx(
                    before["value_sum"] * scale, rel=1e-4
                )
                if quantization == "fp8":
                    assert after["scale_sum"] == pytest.approx(
                        before["scale_sum"] * scale, rel=1e-3
                    )
                assert after["embedding"] != before["embedding"]

                assert llm.reset_prefix_cache()
                graph = llm.generate([prompt], params, use_tqdm=False)[0]
                assert graph.num_cached_tokens == 0
                assert llm.reset_prefix_cache()
                fast = llm.generate([prompt], fast_params, use_tqdm=False)[0]
                assert fast.outputs[0].token_ids == graph.outputs[0].token_ids
                assert llm.reset_prefix_cache()
                llm.collective_rpc(set_graph_enabled, args=(False,))
                eager = llm.generate([prompt], params, use_tqdm=False)[0]
                llm.collective_rpc(set_graph_enabled, args=(True,))
                assert eager.outputs[0].token_ids == graph.outputs[0].token_ids
                for token, graph_probs, eager_probs in zip(
                    graph.outputs[0].token_ids,
                    graph.outputs[0].logprobs,
                    eager.outputs[0].logprobs,
                ):
                    assert graph_probs[token].logprob == pytest.approx(
                        eager_probs[token].logprob, abs=1e-3
                    )
                assert graph.outputs[0].token_ids != previous.outputs[0].token_ids
                previous = graph
        finally:
            trainer.shutdown()


@pytest.mark.skipif(
    not os.environ.get("IRWKV_RWKV_TEST_MODEL"),
    reason="IRWKV_RWKV_TEST_MODEL must point to a local RWKV checkpoint",
)
@pytest.mark.parametrize("state_dtype", ["float32", "float16"])
def test_real_model_continuation_matches_full_history_prefill(
    irwkv_runner, state_dtype
) -> None:
    """Resuming the next turn from the previous turn's committed state matches
    prefilling the whole history: S(P + delta) == Advance(S(P), delta)."""
    model_path = os.environ["IRWKV_RWKV_TEST_MODEL"]
    params = SamplingParams(
        temperature=0.0,
        top_k=1,
        max_tokens=40,
        ignore_eos=True,
        logprobs=3,
        presence_penalty=0,
        frequency_penalty=0,
        penalty_decay=1,
        detokenize=False,
    )
    prompt = list(range(1, 66))
    replies = {}
    continuations = {}
    for prefix_caching in (False, True):
        with irwkv_runner(
            model_path,
            dtype="bfloat16",
            max_model_len=256,
            max_num_seqs=4,
            gpu_memory_utilization=0.8,
            num_gpu_blocks_override=64,
            mamba_ssm_cache_dtype=state_dtype,
            enable_chunked_prefill=True,
            enable_prefix_caching=prefix_caching,
        ) as runner:
            reply = runner.llm.generate([{"prompt_token_ids": prompt}], params)[0]
            history = [*prompt, *reply.outputs[0].token_ids, *range(70, 80)]
            replies[prefix_caching] = reply.outputs[0]
            continuations[prefix_caching] = runner.llm.generate(
                [{"prompt_token_ids": history}], params
            )[0]

    assert replies[True].token_ids == replies[False].token_ids
    # The reply's last token is sampled but never consumed, so the first turn
    # commits 65 + 40 - 1 = 104 tokens, last aligned at 96.
    assert continuations[True].num_cached_tokens == 96
    assert not continuations[False].num_cached_tokens
    resumed = continuations[True].outputs[0]
    prefilled = continuations[False].outputs[0]
    assert resumed.token_ids == prefilled.token_ids
    assert resumed.logprobs == prefilled.logprobs


@pytest.mark.skipif(
    not os.environ.get("IRWKV_RWKV_TEST_MODEL") or torch.accelerator.device_count() < 2,
    reason="a local RWKV checkpoint and two GPUs are required",
)
def test_real_model_uneven_pipeline_matches_single_gpu(irwkv_runner, monkeypatch):
    model_path = os.environ["IRWKV_RWKV_TEST_MODEL"]
    with open(os.path.join(model_path, "config.json")) as config_file:
        num_layers = json.load(config_file)["num_hidden_layers"]
    first_stage = num_layers // 2 - 1
    params = SamplingParams(
        temperature=0,
        max_tokens=8,
        ignore_eos=True,
        logprobs=1,
        detokenize=False,
    )
    prompts = [
        {"prompt_token_ids": list(range(1, 34))},
        {"prompt_token_ids": list(range(7, 54))},
    ]
    outputs = []
    monkeypatch.delenv("IRWKV_PP_LAYER_PARTITION", raising=False)
    for pp_size in (1, 2):
        if pp_size == 2:
            monkeypatch.setenv(
                "IRWKV_PP_LAYER_PARTITION", f"{first_stage},{num_layers - first_stage}"
            )
        with irwkv_runner(
            model_path,
            dtype="bfloat16",
            pipeline_parallel_size=pp_size,
            max_model_len=128,
            max_num_batched_tokens=128,
            max_num_seqs=4,
            gpu_memory_utilization=0.7,
            num_gpu_blocks_override=16,
            enable_prefix_caching=False,
            enforce_eager=True,
        ) as runner:
            outputs.append(runner.llm.generate(prompts, params))

    for single, pipeline in zip(*outputs):
        expected, actual = single.outputs[0], pipeline.outputs[0]
        assert actual.token_ids == expected.token_ids
        for token, expected_probs, actual_probs in zip(
            expected.token_ids, expected.logprobs, actual.logprobs
        ):
            assert actual_probs[token].logprob == pytest.approx(
                expected_probs[token].logprob, abs=1e-3
            )


def test_reasoning_end_handles_markers_split_across_tokens():
    from irwkv.reasoning import ReasoningParserManager
    from tests.parser.engine.conftest import make_mock_tokenizer

    tokenizer = make_mock_tokenizer(
        {"<": 1, "think": 2, ">": 3, "</": 4, "answer": 5},
        special_tokens=[],
    )
    parser = ReasoningParserManager.get_reasoning_parser("rwkv")(tokenizer)
    tokens = [1, 2, 3, 5, 4, 2, 3, 5]

    assert not parser.is_reasoning_end(tokens[:6])
    assert parser.is_reasoning_end(tokens)
    assert not parser.is_reasoning_end_streaming(tokens[:6], tokens[5:6])
    assert parser.is_reasoning_end_streaming(tokens[:7], tokens[6:7])
    assert parser.extract_content_ids(tokens) == [5]
    assert not parser.is_reasoning_end(tokens + [1, 2, 3])
    assert not parser.is_reasoning_end(tokens + [1, 2])


def test_structured_output_waits_for_split_reasoning_end():
    from irwkv.reasoning import ReasoningParserManager
    from irwkv.v1.structured_output import ConstraintBounds, StructuredOutputManager
    from tests.parser.engine.conftest import make_mock_tokenizer

    tokenizer = make_mock_tokenizer(
        {"<": 1, "think": 2, ">": 3, "</": 4, "answer": 5},
        special_tokens=[],
    )
    parser = ReasoningParserManager.get_reasoning_parser("rwkv")(tokenizer)
    manager = SimpleNamespace(enable_in_reasoning=False, _get_reasoner=lambda _: parser)
    request = SimpleNamespace(
        structured_output_request=SimpleNamespace(reasoning_ended=False),
        all_token_ids=[1, 2, 3, 5, 4],
    )

    bounds = StructuredOutputManager._get_constraint_bounds(manager, request, [2, 3, 5])
    assert bounds == ConstraintBounds(2, 2)


def test_reasoning_parser_streams_text_across_split_markers():
    from irwkv.reasoning import ReasoningParserManager
    from tests.parser.engine.conftest import make_mock_tokenizer

    tokenizer = make_mock_tokenizer(
        {"thought": 1, "</": 2, "think": 3, ">": 4, "answer": 5},
        special_tokens=[],
    )
    parser = ReasoningParserManager.get_reasoning_parser("rwkv")(tokenizer)
    tokens = [1, 2, 3, 4, 5]
    assert parser.extract_reasoning("thought</think>answer", MagicMock()) == (
        "thought",
        "answer",
    )

    previous_text = ""
    reasoning, content = "", ""
    for i, token in enumerate(tokens):
        current_text = tokenizer.decode(tokens[: i + 1])
        delta = parser.extract_reasoning_streaming(
            previous_text,
            current_text,
            current_text[len(previous_text) :],
            tokens[:i],
            tokens[: i + 1],
            [token],
        )
        if delta:
            reasoning += delta.reasoning or ""
            content += delta.content or ""
        previous_text = current_text
    delta = parser.finish_streaming()
    if delta:
        reasoning += delta.reasoning or ""
        content += delta.content or ""
    assert (reasoning, content) == ("thought", "answer")


@pytest.mark.parametrize(
    ("prompt", "output", "expected_reasoning"),
    [
        ([1, 2], [3, 5, 4, 2, 3, 6], "thought"),
        ([1, 2, 3, 4, 2], [3, 6], None),
    ],
)
def test_reasoning_parser_completes_marker_from_prompt(
    prompt, output, expected_reasoning
):
    from irwkv.parser.parser_manager import ParserManager
    from tests.parser.engine.conftest import make_mock_tokenizer

    tokenizer = make_mock_tokenizer(
        {"<": 1, "think": 2, ">": 3, "</": 4, "thought": 5, "answer": 6},
        special_tokens=[],
    )
    parser_cls = ParserManager.get_parser(reasoning_parser_name="rwkv")
    assert parser_cls is not None
    request = MagicMock(tool_choice="none", include_reasoning=True)

    parser = parser_cls(tokenizer)
    parser.set_prompt_token_ids(prompt)
    reasoning, content, _ = parser.parse(tokenizer.decode(output), request)
    assert (reasoning, content) == (expected_reasoning, "answer")
    assert parser.count_reasoning_tokens(output) == (1 if expected_reasoning else 0)

    parser = parser_cls(tokenizer)
    reasoning, content = "", ""
    for token in output:
        delta = parser.parse_delta(
            tokenizer.decode([token]), [token], request, prompt, finished=False
        )
        if delta:
            reasoning += delta.reasoning or ""
            content += delta.content or ""
    assert (reasoning or None, content) == (expected_reasoning, "answer")


def test_structured_output_keeps_content_merged_with_reasoning_end():
    from irwkv.reasoning import ReasoningParserManager
    from irwkv.v1.structured_output import StructuredOutputManager
    from irwkv.v1.structured_output.backend_types import StructuredOutputGrammar
    from tests.parser.engine.conftest import make_mock_tokenizer

    tokenizer = make_mock_tokenizer(
        {"<": 1, "think": 2, ">": 3, "</": 4, ">{": 7, "}": 8, "{": 9},
        special_tokens=[],
    )
    tokenizer.encode.side_effect = lambda text, **kwargs: [9] if text == "{" else []
    parser = ReasoningParserManager.get_reasoning_parser("rwkv")(tokenizer)
    grammar = MagicMock(spec=StructuredOutputGrammar)
    grammar.accept_tokens.return_value = True
    grammar.validate_tokens.side_effect = lambda tokens: tokens
    grammar.is_terminated.return_value = False
    grammar.fill_bitmask.side_effect = lambda mask, index: mask[index].fill_(123)
    request = SimpleNamespace(
        request_id="rwkv",
        use_structured_output=True,
        structured_output_request=SimpleNamespace(
            reasoning_ended=False, grammar=grammar
        ),
        all_token_ids=[1, 2, 3, 4, 2],
    )
    manager = StructuredOutputManager.__new__(StructuredOutputManager)
    manager.enable_in_reasoning = False
    manager._get_reasoner = lambda _: parser
    manager._grammar_bitmask = torch.zeros((1, 1), dtype=torch.int32)
    manager._full_mask = -1
    manager.fill_bitmask_parallel_threshold = 8
    masks = manager.grammar_bitmask({"rwkv": request}, ["rwkv"])
    assert masks[:, 0].tolist() == [-1]
    request.all_token_ids.append(7)
    assert manager.accept_tokens(request, [7])
    grammar.accept_tokens.assert_called_once_with("rwkv", [9])
    assert request.structured_output_request.reasoning_ended
    masks = manager.grammar_bitmask({"rwkv": request}, ["rwkv"])
    assert masks[:, 0].tolist() == [123]


def test_guidance_uses_rwkv_byte_vocabulary():
    from transformers import TokenizersBackend

    from irwkv.v1.structured_output.backend_guidance import GuidanceBackend

    tokenizer = MagicMock(spec=TokenizersBackend)
    tokenizer.backend_tokenizer.model = type("RwkvTrie", (), {})()
    tokenizer.get_vocab.return_value = {
        "<eos>": 0,
        "Ā": 1,
        "Ã": 2,
        "A": 3,
        "Ġ": 4,
        "©": 5,
    }
    tokenizer.eos_token_id = 0
    tokenizer.bos_token_id = None
    tokenizer.all_special_ids = [0]
    tokenizer.__len__.return_value = 6

    def encode(text, **kwargs):
        if not isinstance(text, str):
            raise TypeError("expected text")
        return [3] if text == "A" else []

    tokenizer.encode.side_effect = encode
    guidance_tokenizer = GuidanceBackend._build_ll_tokenizer(tokenizer, 8)
    assert guidance_tokenizer.vocab_size == 8
    assert guidance_tokenizer.decode_bytes([1, 2, 5, 3, 4]) == b"\x00\xc3\xa9A "
    assert guidance_tokenizer.tokenize_str("A") == [3]


def test_lm_format_enforcer_accepts_a_constrained_choice():
    from irwkv.config import IrwkvConfig
    from irwkv.v1.structured_output.backend_lm_format_enforcer import (
        LMFormatEnforcerBackend,
    )
    from irwkv.v1.structured_output.backend_types import StructuredOutputOptions

    tokenizer = MagicMock()
    tokenizer.eos_token_id = 0
    tokenizer.all_special_ids = [0]
    tokenizer.encode.return_value = [1]
    vocabulary = ["", "0", "yes", "no"]
    tokenizer.decode.side_effect = lambda ids: "".join(vocabulary[i] for i in ids)

    backend = LMFormatEnforcerBackend(IrwkvConfig(), tokenizer, len(vocabulary))
    grammar = backend.compile_grammar(StructuredOutputOptions.CHOICE, '["yes"]')

    assert grammar.accept_tokens("request", [2])
    grammar.reset()
    assert not grammar.accept_tokens("request", [3])


@pytest.mark.parametrize("native", [False, True])
def test_rwkv7s_loop_gate_matches_packed_training_across_pp(monkeypatch, native):
    from irwkv.model_executor.models import rwkv7s

    pp = SimpleNamespace(is_first_rank=True, is_last_rank=False)
    monkeypatch.setattr(rwkv7s, "get_pp_group", lambda: pp)
    monkeypatch.setattr(rwkv7s, "get_rwkv_metadata", lambda: None)
    model = object.__new__(rwkv7s.Rwkv7sModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        hidden_size=1,
        loop_layer_index_start=1,
        loop_layer_index_end=3,
        native_nvfp4_lora=native,
    )
    model.rwkv_state = SimpleNamespace(state_dtype=torch.float32)
    model.loop_gate = torch.tensor([0.9], dtype=torch.float32)
    model.set_aux_hidden_state_layers((0, 1))

    # Both residual sums and their FP32 difference are sensitive to BF16 rounding.
    x, r, y, s = torch.tensor([1, 1 / 256, -1, -5 / 512], dtype=torch.bfloat16).view(
        4, 1, 1
    )
    model._embed = lambda *_: torch.zeros_like(x)
    if native:
        x, r, y, s = (a.float() for a in (x, r, y, s))
    model.layers = [lambda *_: (x, r, x.bfloat16()), lambda *_: (y, s, x.bfloat16())]
    model.start_layer, model.end_layer = 0, 1
    prelude = model(None, None, None)
    pp.is_first_rank = False
    model.start_layer, model.end_layer = 1, 2
    buffers = model.make_empty_intermediate_tensors(1, torch.bfloat16, "cpu")
    assert buffers["v_first"].dtype == torch.bfloat16
    for key, value in prelude.tensors.items():
        assert buffers[key].dtype == value.dtype
        buffers[key].copy_(value)
    gated = model(None, buffers, None)

    before, after = x + r, y + s
    delta = after.float() - before.float()
    expected = before + (delta * model.loop_gate).to(before.dtype)
    actual = gated["hidden_states"] + gated["residual"]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(gated["aux_0"], before, rtol=0, atol=0)
    torch.testing.assert_close(gated["aux_1"], after, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@torch.inference_mode()
def test_rwkv7s_shared_expert_matches_prefill_in_decode():
    from irwkv.model_executor.models.rwkv7s import Rwkv7sMLP
    from irwkv.utils.torch_utils import set_default_torch_dtype

    with (
        torch.random.fork_rng(),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        torch.manual_seed(42)
        shared = Rwkv7sMLP(4096, 2048)
        hidden = torch.randn(449, 4096)

    prefill = shared(hidden)
    for rows in (2, 64, 448):
        prefix = shared(hidden[:rows])
        torch.testing.assert_close(prefix, prefill[:rows], rtol=0, atol=0)


@pytest.mark.parametrize("lora", [False, True])
def test_rwkv7s_fused_moe_empty_tokens(lora):
    from irwkv.model_executor.layers.fused_moe import fused_moe

    hidden = torch.empty(0, 128, dtype=torch.bfloat16)
    packed = torch.empty(4, 128, 64, dtype=torch.uint8)
    a = torch.empty(4, 16, 128, dtype=torch.bfloat16) if lora else None
    b = torch.empty(4, 128, 16, dtype=torch.bfloat16) if lora else None
    output = fused_moe(
        hidden,
        packed,
        packed,
        torch.empty(0, 2, dtype=torch.float32),
        torch.empty(0, 2, dtype=torch.int32),
        precision="nvfp4",
        expert_weight_only=True,
        up_proj_lora_a=a,
        up_proj_lora_b=b,
        down_proj_lora_a=a,
        down_proj_lora_b=b,
    )
    assert output.shape == hidden.shape and output.device == hidden.device
    assert output.dtype == (torch.float32 if lora else hidden.dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_rwkv7s_expert_weight_only_rejects_fp8_activation_fallback(monkeypatch):
    from irwkv.model_executor.layers import fused_moe
    from irwkv.model_executor.models.rwkv7s import Rwkv7sExperts

    config = SimpleNamespace(
        num_experts=4,
        hidden_size=128,
        moe_intermediate_size=128,
        expert_weight_only=True,
    )
    monkeypatch.setattr(fused_moe, "_get_moe_layer", lambda *args: None)
    with torch.device("cuda"):
        experts = Rwkv7sExperts(config, precision="fp8")
        hidden = torch.zeros(1, 128, dtype=torch.bfloat16)
        ids = torch.tensor([[0, 1]])
        weights = torch.tensor([[0.5, 0.5]])
    with pytest.raises(RuntimeError, match="expert_weight_only.*W8A16"):
        experts(hidden, ids, weights)


def _require_rwkv7s_moe(precision, expert_weight_only):
    major, minor = torch.cuda.get_device_capability()
    if precision != "bf16" and (major, minor) not in ((12, 0), (12, 1)):
        pytest.skip("Tests the quantized FlashInfer MoE kernels on SM120/SM121")
    if expert_weight_only:
        from flashinfer.cutile import is_cuda_tile_available
        from flashinfer.fused_moe import CuTileBf16Config

        if precision == "bf16" and not CuTileBf16Config.supported(10 * major + minor):
            pytest.skip("FlashInfer BF16 cuTile MoE is unsupported on this device")
        if not is_cuda_tile_available():
            pytest.skip("FlashInfer weight-only MoE requires the cuTile compiler")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@torch.inference_mode()
def test_rwkv7s_native_lora_per_token_graph():
    from irwkv.model_executor.models.rwkv7s import Rwkv7sExperts

    _require_rwkv7s_moe("nvfp4", True)
    config = SimpleNamespace(
        num_experts=4,
        hidden_size=128,
        moe_intermediate_size=256,
        native_nvfp4_lora=True,
        expert_lora_rank=16,
    )
    with torch.device("cuda"):
        bank = Rwkv7sExperts(config, precision="nvfp4")
        for name, width in (("up_proj", 128), ("down_proj", 256)):
            bank.get_parameter(name).fill_(0x22)
            bank.get_buffer(name + "_scale").fill_(0.5)
            bank.get_buffer(name + "_global_scale").fill_(2 / width)
            for suffix in ("_lora_a", "_lora_b"):
                assert bank.get_parameter(name + suffix).dtype == torch.float32
            bank.get_parameter(name + "_lora_a")[:, 0, 0] = 1
        x = torch.ones((17, 128), dtype=torch.bfloat16)
        ids = torch.tensor([[0, 2]]).repeat(17, 1)
        weights = torch.tensor([[0.25, 0.75]]).repeat(17, 1)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        bank(x, ids, weights)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = bank(x, ids, weights)
    graph.replay()
    baseline = actual.clone()
    x[1::2].mul_(1024)
    x[2::2].zero_()
    graph.replay()
    assert torch.equal(actual[0], baseline[0])
    assert not actual[2::2].count_nonzero()
    bank.up_proj_lora_b[:, :, 0] = 2**-12
    graph.replay()
    delta = actual[0] - baseline[0]
    assert actual.dtype == torch.float32
    torch.testing.assert_close(delta, torch.full_like(delta, 2**-11), rtol=0.02, atol=0)
    assert torch.equal(bank(x[:1], ids[:1], weights[:1]), actual[:1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize(
    ("precision", "tokens", "intermediate"),
    [
        ("bf16", 3, 256),
        ("fp8", 3, 256),
        ("nvfp4", 3, 192),
        ("nvfp4", 65, 192),
        ("nvfp4", 65, 256),
    ],
)
@torch.inference_mode()
def test_rwkv7s_expert_lora_cuda_graph_replays_updated_factors(
    precision, tokens, intermediate
):
    from irwkv.model_executor.layers.fused_moe import _get_lora_workspace
    from irwkv.model_executor.models.rwkv7s import Rwkv7sExperts

    _require_rwkv7s_moe(precision, True)
    config = SimpleNamespace(
        num_experts=4,
        hidden_size=128,
        moe_intermediate_size=intermediate,
        expert_weight_only=True,
        expert_lora_rank=16,
        expert_lora_scale=0.5,
    )
    with torch.device("cuda"):
        experts = Rwkv7sExperts(config, precision=precision)
        # The quantized base rounds to 1 in BF16 until the expert update is added.
        gain = 1.0 if precision == "bf16" else 1 + 2**-9
        for name, width in (
            ("up_proj", config.hidden_size),
            ("down_proj", config.moe_intermediate_size),
        ):
            multiplier = (gain if name == "up_proj" else 1) / width
            weight = experts.get_parameter(name)
            if precision == "bf16":
                weight.fill_(multiplier)
                continue
            scale = experts.get_buffer(name + "_scale")
            if precision == "nvfp4":
                weight.fill_(0x22)  # Two E2M1 ones.
                scale.fill_(0.5)
                experts.get_buffer(name + "_global_scale").fill_(2 * multiplier)
            else:
                weight.fill_(1)
                scale.fill_(multiplier)
        values = (torch.arange(tokens) % 3 - 1).float()
        hidden = values[:, None].expand(-1, config.hidden_size).contiguous().bfloat16()
        ids = (torch.arange(tokens)[:, None] + torch.tensor([3, 1])) % 4
        weights = torch.tensor([[0.25, 0.75]]).repeat(tokens, 1)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        experts(hidden, ids, weights)
    eager_cache = _get_lora_workspace.cache_info()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = experts(hidden, ids, weights)
    assert _get_lora_workspace.cache_info() == eager_cache
    _get_lora_workspace.cache_clear()
    graph.replay()
    up = hidden.float() * gain
    activated = up.relu().square()
    high = activated.bfloat16()
    expected = high.float() + (activated - high).bfloat16().float()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # Rank-one updates select the first column of each constant input row.
    for name in ("up_proj", "down_proj"):
        experts.get_parameter(name + "_lora_a")[:, 0, 0] = 1
    gains = (torch.arange(4, device="cuda", dtype=torch.float32) + 1) / 512
    experts.up_proj_lora_b[:, :, 0] = gains[:, None]
    experts.down_proj_lora_b[:, :, 0] = -1
    # Token 2 gives expert 2 enough weight to expose premature base rounding.
    ids.sub_(1).remainder_(4)
    graph.replay()
    up = values[:, None] * (gain + 0.5 * gains[ids])
    activated = up.float().relu().square()
    high = activated.bfloat16()
    down = 0.5 * high.float() + (activated - high).bfloat16().float()
    expected = (down * weights).sum(1, keepdim=True)
    torch.testing.assert_close(actual, expected.expand_as(actual), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize(
    ("precision", "num_tokens", "expert_weight_only"),
    [
        (precision, num_tokens, False)
        for precision in ("bf16", "fp8", "nvfp4")
        for num_tokens in (8, 49, 257, 2049)
    ]
    + [("bf16", 65, True), ("nvfp4", 65, True)],
)
@torch.inference_mode()
def test_rwkv7s_fused_moe_matches_experts_in_cuda_graph(
    precision, num_tokens, expert_weight_only
):
    from transformers.models.rwkv7s.configuration_rwkv7s import Rwkv7sConfig
    from transformers.models.rwkv7s.modeling_rwkv7s import Rwkv7sExperts as HfExperts

    from irwkv.model_executor.layers.fused_moe import (
        quantize_fp8_expert_weight,
        quantize_nvfp4_expert_weight,
    )
    from irwkv.model_executor.models.rwkv7s import Rwkv7sExperts

    _require_rwkv7s_moe(precision, expert_weight_only)
    if expert_weight_only:
        config = Rwkv7sConfig(hidden_size=256, moe_intermediate_size=192, num_experts=8)
        config.expert_weight_only = precision == "bf16"
    else:
        config = Rwkv7sConfig(
            hidden_size=128, moe_intermediate_size=128, num_experts=60
        )
    with torch.device("cuda"):
        experts = Rwkv7sExperts(config, precision=precision)
        reference = HfExperts(config).bfloat16()
    generator = torch.Generator(device="cuda").manual_seed(42)
    for name in ("up_proj", "down_proj"):
        weight = reference.get_parameter(name)
        weight.normal_(std=0.1, generator=generator)
        destination = experts.get_parameter(name)
        if precision == "bf16":
            destination.copy_(weight)
        elif precision == "fp8":
            quantize_fp8_expert_weight(
                weight, destination, experts.get_buffer(f"{name}_scale")
            )
        else:
            quantize_nvfp4_expert_weight(
                weight,
                destination,
                experts.get_buffer(f"{name}_scale"),
                experts.get_buffer(f"{name}_global_scale"),
            )
    hidden = torch.randn(
        num_tokens,
        config.hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    weights = torch.rand(num_tokens, 2, device="cuda", generator=generator)
    routes = (
        torch.rand(num_tokens, config.num_experts, device="cuda", generator=generator)
        .topk(2)
        .indices
    )
    # Live CUDA-graph padding is routed to expert zero with a zero weight.
    if num_tokens > 64:
        routes[::17] = 0
        weights[::17] = 0

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        experts(hidden, routes, weights)
        if expert_weight_only:
            if precision == "nvfp4":
                # Switch backends on the same stream with the same packed weights.
                experts.expert_weight_only = True
            prefix = experts(hidden[:17], routes[:17], weights[:17]).clone()
            output = experts(hidden, routes, weights)
            torch.testing.assert_close(output[:17], prefix, rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = experts(hidden, routes, weights)
    for route_shift in (0, 1):
        routes.add_(route_shift).remainder_(config.num_experts)
        graph.replay()
        expected = reference(hidden, routes, weights)
        tolerance = {"bf16": 0.01, "fp8": 0.075, "nvfp4": 0.23}[precision]
        assert (
            actual.float() - expected.float()
        ).norm() / expected.float().norm() < tolerance


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize(
    ("architecture", "quantization", "expert_weight_only", "expected_quantized"),
    [
        ("rwkv7", "fp8", False, 8),
        ("rwkv7s", None, False, 0),
        ("rwkv7s", None, True, 0),
        ("rwkv7s", "fp8", False, 32),
        ("rwkv7s", "nvfp4_mixed", False, 32),
        ("rwkv7s", "fp8", True, 8),
        ("rwkv7s", "nvfp4_mixed", True, 8),
    ],
)
@pytest.mark.parametrize("num_tokens", [8, 49])
@pytest.mark.parametrize("reload_mode", ["layerwise", "direct"])
@torch.inference_mode()
def test_rwkv_graph_and_checkpoint_reload(
    _single_rank,
    default_irwkv_config,
    monkeypatch,
    architecture,
    quantization,
    expert_weight_only,
    expected_quantized,
    num_tokens,
    reload_mode,
):
    from irwkv.forward_context import set_forward_context
    from irwkv.model_executor.models.rwkv7s import Rwkv7sForCausalLM
    from irwkv.utils.torch_utils import set_default_torch_dtype

    if architecture == "rwkv7s":
        _require_rwkv7s_moe(quantization or "bf16", expert_weight_only)
    monkeypatch.setenv("IRWKV_RELOAD_MODE", reload_mode)
    device = torch.device("cuda")
    model_cls = RwkvForCausalLM if architecture == "rwkv7" else Rwkv7sForCausalLM
    decode = num_tokens <= 32
    batch_size = num_tokens if decode else 1
    max_seqlen = 1 if decode else num_tokens

    bf16_weight_only = expert_weight_only and quantization is None
    merged_lora = (
        expert_weight_only
        and quantization == "nvfp4_mixed"
        and (not decode or reload_mode == "direct")
    )
    exact_reload = bf16_weight_only or merged_lora
    lora = None
    if expert_weight_only and not merged_lora:
        lora = {**_LORA, "target_modules": ["r_proj"], "use_nora": False}

    def make_model(quantization, *, weight_only=expert_weight_only):
        config = _tiny_model_irwkv_config(lora)
        config.model_config.quantization = quantization
        config.model_config.max_model_len = 128
        config.device_config.device = device
        config.scheduler_config.max_num_seqs = batch_size
        config.num_speculative_tokens = 0
        hf = config.model_config.hf_config
        hf.architecture_version = architecture
        if architecture == "rwkv7s":
            hf.expert_weight_only = weight_only
            hf.num_experts = 4
            hf.num_experts_per_tok = 2
            hf.num_hidden_layers = 4
            hf.low_precision_edge_layers = 1
            hf.moe_intermediate_size = 256 if bf16_weight_only else 128
            hf.shared_expert_intermediate_size = 64
            hf.deep_embed_dim = 8
            hf.rosa_dim = 16
            hf.routed_scaling_factor = 1.0
            hf.norm_topk_prob = True
            hf.loop_layer_index_start = 1
            hf.loop_layer_index_end = 3
        with device, set_default_torch_dtype(torch.bfloat16):
            model = model_cls(irwkv_config=config)
            record_metadata_for_reloading(model)
        cache = model.get_rwkv_state_layer()
        spec = cache.get_kv_cache_spec(config)
        cache.bind_kv_cache(
            torch.zeros(
                (batch_size, spec.page_size_bytes), dtype=torch.int8, device=device
            )
        )
        return model

    reference = make_model(None, weight_only=False)
    model = make_model(quantization)
    generator = torch.Generator(device=device).manual_seed(42)
    weights = {}
    for name, param in reference.named_parameters():
        source = param.T if name.endswith(".mlp.value.weight") else param
        if name.endswith("norm.weight"):
            weights[name] = torch.ones_like(source)
        else:
            residual_projection = name.endswith(
                (
                    ".o_proj.weight",
                    ".mlp.value.weight",
                    ".down_proj",
                    ".down_proj.weight",
                )
            )
            std = 0.04 if residual_projection else 0.12
            weights[name] = torch.empty_like(source).normal_(
                std=std, generator=generator
            )
    for name, buffer in reference.named_buffers():
        if name.endswith(".gate.e_score_correction_bias"):
            weights[name] = torch.zeros_like(buffer)
    for target in (model, reference):
        target.load_weights(weights.items())
        record_checkpoint_layout(target)
        target.process_weights_after_loading()

    slots = torch.arange(batch_size, dtype=torch.int32, device=device)
    metadata = RwkvAttentionMetadata(
        cu_seqlens=torch.arange(
            0, num_tokens + 1, max_seqlen, dtype=torch.int32, device=device
        ),
        state_indices=slots,
        batch_size=batch_size,
        max_seqlen=max_seqlen,
        token_capacity=num_tokens,
        sequence_capacity=batch_size,
        max_seqlen_capacity=max_seqlen,
        num_active_tokens=torch.tensor(num_tokens, dtype=torch.int32, device=device),
        num_active_sequences=torch.tensor(batch_size, dtype=torch.int32, device=device),
        retain_ticket=True,
        rosa_slot_indices=slots,
    )
    input_ids = torch.arange(1, num_tokens + 1, device=device)
    positions = torch.arange(num_tokens, device=device)

    def reset(target):
        cache = target.get_rwkv_state_layer()
        cache.reset_state_slots(slots)
        if architecture == "rwkv7s":
            cache.rosa_state.lengths.zero_()

    def logits(target, metadata):
        with set_forward_context(metadata, default_irwkv_config, num_tokens=num_tokens):
            return target.compute_logits(target(input_ids, positions))

    def assert_bf16_parity(actual, expected, tolerance=0.20):
        assert (actual - expected).norm() / expected.norm() < tolerance

    # The profile run skips layer norms and is only used to probe memory.
    assert torch.isfinite(logits(model, None)).all()
    graph_metadata = replace(metadata)
    reset(reference)
    reference.get_rwkv_state_layer().warmup_live_metadata(metadata)
    expected = logits(reference, metadata)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        model.get_rwkv_state_layer().warmup_live_metadata(graph_metadata)
        reset(model)
        eager = logits(model, graph_metadata)
        reset(model)
    graph_metadata.validated_metadata = None
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = logits(model, graph_metadata)
    reset(model)
    graph.replay()
    if bf16_weight_only:
        torch.testing.assert_close(actual, eager, rtol=0, atol=0)
    assert_bf16_parity(actual, expected)
    before = actual.clone()

    def tensors(target):
        return dict(target.named_parameters()) | dict(target.named_buffers())

    expected_precisions = {
        None: ["bf16"] * 4,
        "fp8": ["fp8"] * 4,
        "nvfp4_mixed": ["fp8", "nvfp4", "nvfp4", "fp8"],
    }
    if architecture == "rwkv7s":
        experts = [layer.mlp.experts for layer in model.model.layers]
        assert [e.precision for e in experts] == expected_precisions[quantization]
        assert [e.expert_weight_only for e in experts] == [expert_weight_only] * 4

    runtime = tensors(model)
    pointers = {name: tensor.data_ptr() for name, tensor in runtime.items()}
    quantized_types = {torch.float8_e4m3fn, torch.uint8}
    quantized_count = sum(
        tensor.dtype in quantized_types for tensor in model.parameters()
    )
    assert quantized_count == expected_quantized
    updates = {}
    for name, tensor in model.named_parameters():
        if tensor.dtype in quantized_types:
            if expert_weight_only:
                assert ".mlp.experts." in name
            updates[name] = weights[name] * -1.5
        else:
            is_lora = ".lora_" in name
            dtype = (
                torch.float32
                if name.endswith((".gate.weight", ".loop_gate")) or is_lora
                else torch.bfloat16
            )
            assert tensor.dtype == dtype, name
            if expert_weight_only and (name.endswith("_proj.weight") or is_lora):
                torch.testing.assert_close(tensor, weights[name], rtol=0, atol=0)
                updates[name] = weights[name] * -1.5
            elif name.endswith((".experts.up_proj", ".experts.down_proj")):
                updates[name] = weights[name] * -1.5

    if merged_lora:
        # Bridge adds the FP32 delta before rounding the merged matrix to BF16.
        for name in updates:
            base = weights[name]
            *batch, rows, cols = base.shape
            a = torch.randn(*batch, 4, cols, device=device, generator=generator)
            b = torch.randn(*batch, rows, 4, device=device, generator=generator)
            updates[name] = (base.float() + (b @ a) * 0.002).bfloat16()

    for name, tensor in model.named_buffers():
        if name.endswith(".gate.e_score_correction_bias"):
            assert tensor.dtype == torch.float32
            updates[name] = torch.full_like(tensor, 0.01)

    def reload(updates, target=model):
        start_reload(target)
        for name, value in updates.items():
            target.load_weights([(name, value)])
            if target is model and quantization is None and ".mlp.experts." in name:
                # Each packet must be consumed before the next projection arrives.
                param = target.get_parameter(name)
                assert param.data_ptr() == pointers[name]
                torch.testing.assert_close(param, value, rtol=0, atol=0)
        finish_reload(
            target,
            SimpleNamespace(
                dtype=torch.bfloat16, word_embeddings_untied_by_checkpoint=False
            ),
            device,
        )
        if target is model:
            assert {
                name: tensor.data_ptr() for name, tensor in tensors(model).items()
            } == pointers

    reload(updates)
    packed = {}
    for name, update in updates.items():
        weight = runtime[name]
        packed[name] = weight.clone()
        if weight.dtype not in quantized_types:
            torch.testing.assert_close(weight, update, rtol=0, atol=0)
            continue

        scale_name = f"{name}_scale"
        scale = runtime[scale_name]
        if weight.dtype == torch.uint8:
            global_scale_name = f"{name}_global_scale"
            global_scale = runtime[global_scale_name]
            amax = update.float().abs().amax(dim=(1, 2))
            expected_global = ((448.0 * 6.0) / amax).reciprocal()
            torch.testing.assert_close(global_scale, expected_global, rtol=0, atol=0)
            assert scale.dtype == torch.float8_e4m3fn
            assert scale.shape == (*update.shape[:-1], update.shape[-1] // 16)
            packed[global_scale_name] = global_scale.clone().unsqueeze(-1)
        else:
            fp32 = update.float()
            axes = (1, 2) if update.ndim == 3 else -1
            expected_scale = fp32.abs().amax(dim=axes).clamp_min(1e-12) / 448.0
            divisor = (
                expected_scale.reshape(-1, 1, 1)
                if update.ndim == 3
                else expected_scale[:, None]
            )
            quantized = (fp32 / divisor).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            torch.testing.assert_close(scale, expected_scale, rtol=0, atol=0)
            torch.testing.assert_close(
                weight.float(), quantized.float(), rtol=0, atol=0
            )
        packed[scale_name] = (
            scale.clone().unsqueeze(-1) if scale.ndim == 1 else scale.clone()
        )

    reset(model)
    graph.replay()
    online = actual.clone()
    assert not torch.equal(online, before)
    reload(updates, reference)
    reset(reference)
    reference.get_rwkv_state_layer().warmup_live_metadata(metadata)
    assert_bf16_parity(online, logits(reference, metadata))

    if exact_reload:
        cold = make_model(quantization)
        cold.load_weights((weights | updates).items())
        cold.process_weights_after_loading()
        reset(cold)
        cold.get_rwkv_state_layer().warmup_live_metadata(metadata)
        torch.testing.assert_close(online, logits(cold, metadata), rtol=0, atol=0)
    if merged_lora:
        checkpoint = tensors(cold)
        for name in packed:
            assert torch.equal(
                runtime[name].view(torch.uint8), checkpoint[name].view(torch.uint8)
            ), name

    reload({name: weights[name] for name in updates})
    # Load checkpoint scales before their weights and across separate batches.
    reload(
        dict(sorted(packed.items(), key=lambda item: not item[0].endswith("_scale")))
    )
    for name, value in packed.items():
        torch.testing.assert_close(
            runtime[name].float(),
            value.reshape_as(runtime[name]).float(),
            rtol=0,
            atol=0,
        )
    reset(model)
    graph.replay()
    tolerance = 0 if exact_reload else 0.005
    torch.testing.assert_close(actual, online, rtol=tolerance, atol=tolerance)


@pytest.fixture
def tiny_rwkv7s_checkpoint(tmp_path):
    from transformers import Rwkv7sConfig, Rwkv7sForCausalLM

    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = Rwkv7sForCausalLM(
            Rwkv7sConfig(
                vocab_size=256,
                hidden_size=64,
                context_length=128,
                num_hidden_layers=4,
                num_experts=4,
                num_experts_per_tok=2,
                deep_embed_dim=8,
                rosa_dim=16,
                moe_intermediate_size=64,
                shared_expert_intermediate_size=64,
                decay_low_rank_dim=8,
                a_low_rank_dim=8,
                v_low_rank_dim=8,
                gate_low_rank_dim=8,
                eos_token_id=None,
            )
        ).bfloat16()
        with torch.no_grad():
            model.model.loop_gate.fill_(0.3)
            for layer in model.model.layers:
                layer.mlp.experts.down_proj.normal_(std=0.03)
                layer.mlp.shared_experts.down_proj.weight.normal_(std=0.03)
                layer.mlp.rosa_proj.weight.normal_(std=0.03)
                layer.mlp.s2.normal_(std=0.03)
    model.save_pretrained(tmp_path)
    return tmp_path


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_rwkv7s_llm_matches_hf_greedy(
    monkeypatch, irwkv_runner, tiny_rwkv7s_checkpoint
):
    from transformers import Rwkv7sForCausalLM

    monkeypatch.setenv("IRWKV_GPU_SYNC_CHECK", "error")

    prompts = [[3, 11, 3, 11, 3, 17], [11, 5, 9, 11, 5]]
    reference = Rwkv7sForCausalLM.from_pretrained(
        tiny_rwkv7s_checkpoint,
        dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()
    expected = []
    expected_routes = []
    routes: list[torch.Tensor] = []
    for layer in reference.model.layers:
        layer.mlp.experts.register_forward_pre_hook(
            lambda module, args: routes.append(args[1].clone())
        )
    with torch.inference_mode():
        for prompt in prompts:
            tokens = torch.tensor([prompt], device="cuda")
            for _ in range(4):
                routes.clear()
                cu_seqlens = tokens.new_tensor([0, tokens.size(1)], dtype=torch.int32)
                new = (
                    reference(tokens, cu_seq_lens_q=cu_seqlens)
                    .logits[:, -1]
                    .argmax(dim=-1, keepdim=True)
                )
                tokens = torch.cat((tokens, new), dim=-1)
            expected.append(tokens[0, -4:].tolist())
            expected_routes.append(torch.stack(routes, dim=1).cpu().numpy())
    del reference

    for enforce_eager in (True, False):
        with irwkv_runner(
            str(tiny_rwkv7s_checkpoint),
            quantization="none",
            skip_tokenizer_init=True,
            generation_config="irwkv",
            max_model_len=32,
            max_num_seqs=4,
            max_num_batched_tokens=16,
            kv_cache_memory_bytes=32 * 1024 * 1024,
            gpu_memory_utilization=0.25,
            enforce_eager=enforce_eager,
            enable_prefix_caching=True,
            enable_return_routed_experts=True,
            async_scheduling=True,
            mamba_ssm_cache_dtype="float32",
            compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, 16]},
        ) as runner:
            results = runner.llm.generate(
                [{"prompt_token_ids": prompt} for prompt in prompts],
                SamplingParams(
                    max_tokens=4, temperature=0, ignore_eos=True, detokenize=False
                ),
                use_tqdm=False,
            )
            assert [list(result.outputs[0].token_ids) for result in results] == expected
            for result, ids in zip(results, expected_routes, strict=True):
                np.testing.assert_array_equal(result.outputs[0].routed_experts, ids)


@pytest.fixture
def tiny_rwkv7s_draft(tmp_path):
    from transformers import Eagle3Rwkv7sForCausalLM, Rwkv7sEagle3Config

    draft = Eagle3Rwkv7sForCausalLM(
        Rwkv7sEagle3Config(
            vocab_size=256,
            draft_vocab_size=256,
            hidden_size=64,
            target_num_hidden_layers=4,
            eagle_aux_hidden_state_layer_ids=[0, 2, 3],
            context_length=128,
            deep_embed_dim=8,
            rosa_dim=16,
            decay_low_rank_dim=8,
            a_low_rank_dim=8,
            v_low_rank_dim=8,
            gate_low_rank_dim=8,
            eos_token_id=None,
        )
    ).bfloat16()
    directory = tmp_path / "draft"
    draft.save_draft_pretrained(directory)
    return directory


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("penalty_decay", [0.0, 0.994])
def test_rwkv7s_eagle3_llm_matches_greedy(
    irwkv_runner, tiny_rwkv7s_checkpoint, tiny_rwkv7s_draft, penalty_decay
):
    prompts = [
        [3, 11, 3, 17],
        [11, 5, 9, 11, 5] * 4,
        [1, 3, 11] * 7,
    ]
    params = SamplingParams(
        max_tokens=41,
        temperature=0,
        ignore_eos=True,
        detokenize=False,
        presence_penalty=1,
        frequency_penalty=0.09,
        penalty_decay=penalty_decay,
    )
    options = dict(
        quantization="none",
        skip_tokenizer_init=True,
        generation_config="irwkv",
        max_model_len=80,
        block_size=16,
        max_num_seqs=4,
        max_num_batched_tokens=16,
        kv_cache_memory_bytes=32 * 1024 * 1024,
        gpu_memory_utilization=0.25,
        async_scheduling=True,
        enable_prefix_caching=True,
        mamba_ssm_cache_dtype="float32",
        compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, 16]},
    )

    def generate(runner, *, expect_cache=False):
        results = runner.llm.generate(
            [{"prompt_token_ids": prompt} for prompt in prompts],
            params,
            use_tqdm=False,
        )
        if expect_cache:
            assert results[1].num_cached_tokens > 0
        return [list(result.outputs[0].token_ids) for result in results]

    def continue_generation(runner, expected, *, expect_cache=False):
        prompt = prompts[1] + expected[1] + [9]
        continuation = params.clone()
        continuation.max_tokens = 5
        result = runner.llm.generate(
            [{"prompt_token_ids": prompt}],
            continuation,
            use_tqdm=False,
        )[0]
        if expect_cache:
            assert result.num_cached_tokens >= 48
        return list(result.outputs[0].token_ids)

    with irwkv_runner(str(tiny_rwkv7s_checkpoint), **options) as runner:
        expected = generate(runner)
        expected_continuation = continue_generation(runner, expected)
    with irwkv_runner(
        str(tiny_rwkv7s_checkpoint),
        speculative_config=dict(
            model=str(tiny_rwkv7s_draft),
            method="eagle3",
            num_speculative_tokens=3,
        ),
        **options,
    ) as runner:
        engine = runner.llm.llm_engine
        assert engine.irwkv_config.scheduler_config.async_scheduling
        assert (
            engine.irwkv_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL
        )
        assert generate(runner) == expected
        assert generate(runner, expect_cache=True) == expected
        assert (
            continue_generation(runner, expected, expect_cache=True)
            == expected_continuation
        )
        assert engine.reset_prefix_cache()
        runner.llm.collective_rpc("reload_weights")
        assert generate(runner) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_rwkv7s_speculative_dp_config_and_capture_sizes(
    tiny_rwkv7s_checkpoint, tiny_rwkv7s_draft
):
    config = EngineArgs(
        model=str(tiny_rwkv7s_checkpoint),
        speculative_config=dict(
            method="eagle3", model=str(tiny_rwkv7s_draft), num_speculative_tokens=3
        ),
        skip_tokenizer_init=True,
        max_model_len=64,
        max_num_seqs=512,
        max_num_batched_tokens=4096,
        data_parallel_size=4,
        async_scheduling=True,
    ).create_engine_config()

    assert config.parallel_config.data_parallel_size == 4
    assert config.scheduler_config.async_scheduling
    assert set(range(1024, 2049, 64)).issubset(
        config.compilation_config.cudagraph_capture_sizes
    )
    config.parallel_config.reconfigure_for_independent_dp_rank()
    assert config.parallel_config.data_parallel_size == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_rwkv7s_eagle3_probabilistic_logprobs(
    irwkv_runner, tiny_rwkv7s_checkpoint, tiny_rwkv7s_draft
):
    from safetensors.torch import load_file, save_file

    # Identical uniform proposal and target distributions accept every draft.
    for path in (tiny_rwkv7s_checkpoint, tiny_rwkv7s_draft):
        weights_path = path / "model.safetensors"
        state = load_file(weights_path)
        state["lm_head.weight"].zero_()
        save_file(state, weights_path, metadata={"format": "pt"})

    with irwkv_runner(
        str(tiny_rwkv7s_checkpoint),
        speculative_config=dict(
            method="eagle3",
            model=str(tiny_rwkv7s_draft),
            num_speculative_tokens=3,
            draft_sample_method="probabilistic",
        ),
        quantization="none",
        skip_tokenizer_init=True,
        generation_config="irwkv",
        max_model_len=64,
        block_size=16,
        enable_prefix_caching=True,
        max_num_seqs=4,
        max_num_batched_tokens=16,
        kv_cache_memory_bytes=32 * 1024 * 1024,
        gpu_memory_utilization=0.25,
        async_scheduling=True,
        kernel_config={"enable_jit_warmup": True, "enable_flashinfer_autotune": False},
        disable_log_stats=False,
        logprobs_mode="raw_logprobs",
        compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, 16]},
    ) as runner:
        results = runner.llm.generate(
            [{"prompt_token_ids": [1, 7, 3, 7, 1] * 3}, {"prompt_token_ids": [2, 5]}],
            SamplingParams(
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                seed=4,
                max_tokens=26,
                logprobs=1,
                detokenize=False,
                ignore_eos=True,
            ),
            use_tqdm=False,
        )
        for result in results:
            output = result.outputs[0]
            assert len(output.token_ids) == len(output.logprobs) == 26
            for token_id, logprobs in zip(
                output.token_ids, output.logprobs, strict=True
            ):
                assert logprobs[token_id].logprob == pytest.approx(-np.log(256))
        assert (
            sum(
                metric.value
                for metric in runner.llm.get_metrics()
                if metric.name == "irwkv:spec_decode_num_accepted_tokens"
            )
            > 0
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@torch.inference_mode()
@pytest.mark.parametrize("own_embedding", [False, True])
def test_rwkv7s_eagle3_draft_matches_hf_and_rolls_back(
    _single_rank, tiny_rwkv7s_checkpoint, tiny_rwkv7s_draft, own_embedding
):
    from safetensors.torch import load_file
    from transformers import Eagle3Rwkv7sForCausalLM as HfDraft
    from transformers import Rwkv7sForCausalLM as HfTarget

    from irwkv.model_executor.models.rwkv7s_eagle3 import Eagle3Rwkv7sForCausalLM
    from irwkv.utils.torch_utils import set_default_torch_dtype

    device = torch.device("cuda")
    target = HfTarget.from_pretrained(
        tiny_rwkv7s_checkpoint, dtype=torch.bfloat16, device_map=device
    ).eval()
    reference = HfDraft.from_pretrained(
        tiny_rwkv7s_draft, dtype=torch.bfloat16, device_map=device
    ).eval()
    reference.bind_target_embeddings(target)

    config = _state_irwkv_config()
    from copy import deepcopy

    config.model_config.hf_config = deepcopy(reference.config)
    config.model_config.hf_config.draft_vocab_size = 128
    config.model_config.max_model_len = 32
    with torch.device(device), set_default_torch_dtype(torch.bfloat16):
        draft = Eagle3Rwkv7sForCausalLM(irwkv_config=config)
    weights = load_file(tiny_rwkv7s_draft / "model.safetensors")
    # Offset maps the draft vocabulary onto a strict subset of the target.
    weights["d2t"] = torch.arange(1, 129, dtype=torch.int64)
    weights["t2d"] = torch.arange(256) % 2 == 1
    weights["lm_head.weight"] = weights["lm_head.weight"][:128].contiguous()
    if own_embedding:
        weights.update(
            {
                name: tensor
                for name, tensor in target.state_dict().items()
                if name
                in (
                    "model.embed_tokens.weight",
                    "model.embedding_norm.weight",
                    "model.embedding_norm.bias",
                )
            }
        )
    draft.load_weights(weights.items())
    draft.process_weights_after_loading()
    assert draft.has_own_embed_tokens == own_embedding
    assert draft._own_embedding_norm_folded == own_embedding
    assert draft.model.layers[0].mlp.down_proj.weight.is_contiguous()

    embedding = torch.nn.Embedding.from_pretrained(
        _load_flashrwkv2().infer_embedding_ln0_forward_varlen(
            target.model.embed_tokens.weight,
            target.model.embedding_norm.weight,
            target.model.embedding_norm.bias,
            eps=target.model.embedding_norm.eps,
        )
    )
    folded = torch.nn.Module()
    folded.embed_tokens = embedding
    folded.embedding_norm = target.model.embedding_norm
    folded._embedding_norm_folded = True
    draft.maybe_share_target_embed(SimpleNamespace(model=folded))
    draft.initialize_state(device, 32, 3)

    tokens = torch.tensor([1, 7, 1, 7, 2], device=device)
    features = torch.randn(
        5,
        192,
        device=device,
        dtype=torch.bfloat16,
        generator=torch.Generator(device=device).manual_seed(19),
    )
    projected = draft.combine_hidden_states(features)
    torch.testing.assert_close(
        draft.combine_hidden_states(features.float()), projected, rtol=0, atol=0
    )
    torch.testing.assert_close(
        projected, reference.model.combine_hidden_states(features)
    )

    slot = torch.zeros(1, dtype=torch.int32, device=device)
    positions = torch.arange(tokens.numel(), device=device)

    def step(ids, hidden, *, accepted=None, decode=False):
        width = ids.numel()
        meta = RwkvAttentionMetadata(
            cu_seqlens=torch.tensor([0, width], dtype=torch.int32, device=device),
            state_indices=slot,
            batch_size=1,
            max_seqlen=width,
            token_capacity=width,
            sequence_capacity=1,
            max_seqlen_capacity=width,
        )
        return draft(
            ids,
            positions[:width],
            hidden,
            metadata=meta,
            seq_accepted_lens=accepted,
            is_decode=decode,
        )

    normed, feedback = step(tokens, projected, accepted=slot.new_tensor([3]))
    expected = reference(tokens[None, :3], projected[None, :3], use_cache=True)
    torch.testing.assert_close(
        feedback[:3], expected.feedback_hidden_state[0], rtol=0.025, atol=0.012
    )
    torch.testing.assert_close(
        draft.compute_logits(normed[:3])[:, draft._target_vocab_ids],
        expected.logits[0, :, :128].float(),
        rtol=0.025,
        atol=0.012,
    )
    assert torch.equal(
        draft.get_top_tokens(normed[:3]), draft.compute_logits(normed[:3]).argmax(-1)
    )
    assert draft.rosa_state.lengths[0].item() == 3

    draft.on_prefill_end(slot)
    _, trial = step(tokens[3:4], feedback[2:3], decode=True)
    _, trial = step(tokens[4:], trial, decode=True)
    assert draft.rosa_state.lengths[0].item() == 5
    draft.on_multi_step_decode_end(slot)
    assert draft.rosa_state.lengths[0].item() == 3

    _, feedback = step(tokens[3:], projected[3:])
    expected = reference(
        tokens[None, 3:], projected[None, 3:], cache=expected.cache, use_cache=True
    )
    torch.testing.assert_close(
        feedback, expected.feedback_hidden_state[0], rtol=0.025, atol=0.012
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@torch.inference_mode()
def test_rwkv7s_aux_hidden_states_match_hf(_single_rank, tiny_rwkv7s_checkpoint):
    from transformers import Rwkv7sForCausalLM as HfTarget

    from irwkv.forward_context import set_forward_context
    from irwkv.model_executor.model_loader import get_model

    device = torch.device("cuda")
    config = EngineArgs(
        model=str(tiny_rwkv7s_checkpoint),
        skip_tokenizer_init=True,
        quantization="none",
        max_model_len=32,
        max_num_seqs=4,
        enforce_eager=True,
        mamba_ssm_cache_dtype="float32",
    ).create_engine_config()
    model = get_model(irwkv_config=config)
    layers = (3, 0, 1, 2)
    model.set_aux_hidden_state_layers(layers)
    cache = model.get_rwkv_state_layer()
    spec = cache.get_kv_cache_spec(config)
    cache.bind_kv_cache(
        torch.zeros((2, spec.page_size_bytes), dtype=torch.int8, device=device)
    )
    assert model.model.loop_gate.dtype == torch.float32
    for layer in model.model.layers:
        assert layer.mlp.gate.weight.dtype == torch.float32
        assert layer.mlp.gate.e_score_correction_bias.dtype == torch.float32

    input_ids = torch.tensor([1, 2, 1, 2, 1, 4], dtype=torch.int64, device=device)
    size = input_ids.numel()
    slots = torch.zeros(1, dtype=torch.int32, device=device)
    metadata = RwkvAttentionMetadata(
        cu_seqlens=torch.tensor([0, size], dtype=torch.int32, device=device),
        state_indices=slots,
        batch_size=1,
        max_seqlen=size,
        token_capacity=size,
        sequence_capacity=1,
        max_seqlen_capacity=size,
        rosa_slot_indices=slots,
    )
    with set_forward_context(metadata, config, num_tokens=size):
        hidden, aux = model(input_ids, torch.arange(size, device=device))
    reference = HfTarget.from_pretrained(
        tiny_rwkv7s_checkpoint, dtype=torch.bfloat16, device_map=device
    ).eval()
    expected = reference(
        input_ids[None],
        cu_seq_lens_q=metadata.cu_seqlens,
        aux_hidden_state_layer_ids=layers,
    )
    torch.testing.assert_close(
        model.compute_logits(hidden), expected.logits[0], rtol=0.025, atol=0.02
    )
    for actual, target in zip(aux, expected.aux_hidden_states, strict=True):
        torch.testing.assert_close(actual, target[0], rtol=0.025, atol=0.012)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("probabilistic", [False, True])
def test_rwkv7s_rejection_sampler_preserves_target_distribution(probabilistic):
    from irwkv.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
        rejection_sample,
    )

    device = torch.device("cuda")
    trials = 8192
    target = torch.tensor([0.10, 0.55, 0.25, 0.10], device=device)
    proposal = torch.tensor([0.58, 0.10, 0.12, 0.20], device=device)
    slots = torch.arange(trials + 1, device=device)
    boundaries = torch.arange(trials + 2, dtype=torch.int32, device=device) * 2
    temp = torch.ones(trials + 1, device=device)
    temp[-1] = 0
    depth = slots.new_tensor([0, 1], dtype=torch.int32).repeat(trials + 1)
    seeds = slots * 17027 + 23
    logits = target.log().repeat(slots.numel() * 2, 1)
    draft_tokens = (
        torch.multinomial(
            proposal,
            trials + 1,
            replacement=True,
            generator=torch.Generator(device=device).manual_seed(37),
        )
        if probabilistic
        else slots.new_ones(slots.shape)
    )
    drafts = proposal.log().repeat(trials + 1, 1, 1) if probabilistic else None
    inputs = slots.new_zeros((trials + 1, 2))
    inputs[:, 1] = draft_tokens
    sampled, counts = rejection_sample(
        logits,
        drafts,
        inputs.flatten(),
        boundaries,
        depth,
        slots,
        slots.repeat_interleave(2),
        depth,
        temp,
        seeds,
        1,
    )
    frequencies = sampled[:-1, 0].bincount(minlength=4).float() / trials
    torch.testing.assert_close(frequencies, target, atol=0.017, rtol=0)
    expected_acceptance = (
        torch.minimum(target, proposal).sum() if probabilistic else target[1]
    )
    torch.testing.assert_close(
        (counts[:-1] == 2).float().mean(), expected_acceptance, atol=0.017, rtol=0
    )
    assert sampled[-1, 0].item() == 1


def test_rwkv7s_align_schedules_overlapping_verification(tiny_rwkv7s_checkpoint):
    from tests.v1.core.utils import create_scheduler

    spec = RwkvStateSpec(
        block_size=16,
        shapes=((1, 64), (1, 64), (1, 1, 64, 64)),
        dtypes=(torch.bfloat16, torch.bfloat16, torch.float32),
        mamba_cache_mode="align",
        num_speculative_blocks=3,
    )
    scheduler = create_scheduler(
        model=str(tiny_rwkv7s_checkpoint),
        enable_prefix_caching=True,
        async_scheduling=True,
        max_model_len=112,
        max_num_batched_tokens=64,
        kv_cache_spec=spec,
        skip_tokenizer_init=True,
    )
    scheduler.num_spec_tokens = 3
    request = Request(
        request_id="overlap",
        prompt_token_ids=list(range(15)),
        sampling_params=SamplingParams(max_tokens=80, ignore_eos=True),
    )
    scheduler.add_request(request)
    prefill = scheduler.schedule()
    assert prefill.num_scheduled_tokens[request.request_id] == 15
    for _ in range(10):
        assert request.num_in_flight_tokens > 0
        output = scheduler.schedule()
        assert output.num_scheduled_tokens == {request.request_id: 4}
        assert len(output.scheduled_spec_decode_tokens[request.request_id]) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize(
    ("penalty_decay", "frequency_penalty"), [(0.0, 0.09), (0.994, 0.09), (1.0, -1.0)]
)
def test_rwkv7s_penalties_match_rapid_sampling(penalty_decay, frequency_penalty):
    from irwkv.v1.worker.gpu.sample.penalties import _rwkv_advance

    flash = _load_flashrwkv2()
    states = flash.setup_sampling_states(0, 1)
    expected = torch.zeros((1, 256), device="cuda")
    actual = torch.zeros_like(expected)
    slot = torch.zeros(1, device="cuda", dtype=torch.int32)
    count = torch.ones_like(slot)
    decay = torch.full((1,), penalty_decay, device="cuda")
    frequency = torch.full_like(decay, frequency_penalty)
    presence = torch.ones_like(decay)

    for token in (7, 3, 7, 1, 3):
        logits = torch.zeros_like(expected)
        logits[0, token] = 8.0
        sampled = flash.infer_sampling_forward_varlen(
            logits,
            expected,
            states,
            slot,
            presence_penalty=presence,
            frequency_penalty=frequency,
            penalty_decay=decay,
            temperature=0.0,
        )
        _rwkv_advance[(1, 1)](
            actual,
            decay,
            frequency,
            presence,
            slot,
            sampled.reshape(1, 1),
            count,
            None,
            1,
            256,
            256,
            False,
            enable_fp_fusion=False,
        )
        torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="Requires CUDA"
            ),
        ),
    ],
)
def test_eagle3_reset_recurrent_state_restores_sleep_tensors_in_place(
    device, monkeypatch
):
    from irwkv.v1.worker.gpu.model_runner import GPUModelRunner
    from irwkv.v1.worker.gpu.spec_decode.eagle import speculator as eagle

    device = torch.device(device)
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_tokens=2, draft_sample_method="greedy"
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=3, max_num_batched_tokens=9),
        model_config=SimpleNamespace(
            max_model_len=16,
            dtype=torch.bfloat16,
            get_inputs_embeds_size=lambda: 1,
            enable_prompt_embeds=False,
            uses_mrope=False,
        ),
        cache_config=SimpleNamespace(mamba_cache_mode="align", mamba_block_size=16),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
    )
    state_layer = SimpleNamespace()
    target = SimpleNamespace(get_rwkv_state_layer=lambda: state_layer)
    draft = MagicMock(config=SimpleNamespace(hidden_size=1))
    monkeypatch.setattr(eagle, "load_eagle_model", lambda *_: draft)

    runner = object.__new__(GPUModelRunner)
    runner.model = target
    runner.speculator = eagle.EagleSpeculator(config, device, target)
    runner.model_state = RwkvModelState(config, target, None, device)

    tensors = (
        (runner.speculator, "slots", [3, 4, 5]),
        (runner.speculator, "dummy_slots", [3, 4, 5]),
        (runner.speculator, "decode_cu", [0, 1, 2, 3]),
        (runner.speculator, "decode_rows", [0, 1, 2]),
        (runner.model_state, "num_accepted_tokens_gpu", [1, 1, 1]),
        (runner.model_state, "_state_block_columns_gpu", [-1, -1, -1]),
        (runner.model_state, "_align_cu", [0, 1, 2, 3]),
    )
    pointers = []
    for owner, name, _ in tensors:
        tensor = getattr(owner, name)
        pointers.append(tensor.data_ptr())
        tensor.zero_()

    runner.reset_recurrent_state()

    for (owner, name, values), pointer in zip(tensors, pointers, strict=True):
        tensor = getattr(owner, name)
        assert tensor.data_ptr() == pointer, name
        assert tensor.tolist() == values, name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_worker_sleep_level2_preserves_non_aliased_speculator_weights():
    from irwkv.v1.worker.gpu_worker import Worker

    device = torch.device("cuda")
    target = torch.nn.Module()
    target.embed = torch.nn.Parameter(torch.full((4, 4), 1.0, device=device))

    spec_model = torch.nn.Module()
    spec_model.embed = target.embed
    spec_model.own_param = torch.nn.Parameter(torch.full((4, 4), 3.0, device=device))
    spec_model.register_buffer("d2t", torch.arange(4, device=device))

    resets: list[bool] = []
    worker = object.__new__(Worker)
    worker.irwkv_config = SimpleNamespace(
        model_config=SimpleNamespace(enable_nccl_comm_suspend=False)
    )
    worker._sleep_mode_backend = MagicMock()
    worker._sleep_saved_parameters = {}
    worker._sleep_saved_buffers = {}
    worker._sleep_saved_speculator_tensors = {}
    worker.model_runner = SimpleNamespace(
        model=target,
        speculator=SimpleNamespace(model=spec_model),
        reset_recurrent_state=lambda: resets.append(True),
    )

    own_ptr = spec_model.own_param.data_ptr()
    d2t_ptr = spec_model.d2t.data_ptr()
    worker._save_sleep_speculator_tensors(target)
    assert set(worker._sleep_saved_speculator_tensors) == {
        "param:own_param",
        "buffer:d2t",
    }

    with torch.no_grad():
        target.embed.fill_(9.0)
        spec_model.own_param.zero_()
        spec_model.d2t.zero_()

    worker.wake_up(tags=["kv_cache"])
    assert not resets
    worker.wake_up(tags=["weights"])
    assert spec_model.own_param.data_ptr() == own_ptr
    assert spec_model.d2t.data_ptr() == d2t_ptr
    assert torch.all(target.embed == 9.0)
    assert torch.all(spec_model.own_param == 3.0)
    assert torch.equal(spec_model.d2t, torch.arange(4, device=device))
    assert resets == [True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_worker_sleep_aborts_interrupted_ipc_reload(monkeypatch, default_irwkv_config):
    from irwkv.config.weight_transfer import WeightTransferConfig
    from irwkv.distributed.weight_transfer.ipc_engine import IPCWeightTransferEngine
    from irwkv.model_executor.models.rwkv7s import Rwkv7sExperts
    from irwkv.v1.worker.gpu_worker import Worker

    monkeypatch.setenv("IRWKV_RELOAD_MODE", "layerwise")
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda: (0, 0))
    config = SimpleNamespace(
        num_experts=2,
        hidden_size=128,
        moe_intermediate_size=128,
        expert_weight_only=True,
    )
    with torch.device("cuda"):
        model = torch.nn.Linear(4, 4, bias=False)
        model.register_buffer("w1_canonical", torch.empty(4), persistent=False)
        model.register_buffer("weight_view", model.weight.detach().T, persistent=False)
        model.experts = Rwkv7sExperts(config, precision="nvfp4")
        record_metadata_for_reloading(model)
    buffers = dict(model.named_buffers())
    for i, buffer in enumerate(buffers.values(), 1):
        buffer.fill_(i)

    worker = object.__new__(Worker)
    worker.irwkv_config = default_irwkv_config
    worker.model_config = default_irwkv_config.model_config = SimpleNamespace(
        enable_nccl_comm_suspend=False, sleep_preserve_parameter_names=[]
    )
    worker.model_runner = MagicMock(model=model)
    worker._sleep_mode_backend = MagicMock()
    worker._weight_update_active = False
    engine = IPCWeightTransferEngine(
        WeightTransferConfig(backend="ipc"),
        default_irwkv_config,
        torch.device("cuda"),
        model,
    )
    worker.weight_transfer_engine = engine

    worker.start_weight_update()
    engine._packed_importer._entry = ((), torch.ones(1))
    model.weight.weight_loader(model.weight, torch.zeros(4, 4, device="cuda"))
    assert model.w1_canonical.is_meta
    assert not model.experts.up_proj_scale.is_meta
    worker.sleep(level=2)
    assert not weight_update_active()
    assert engine._packed_importer._entry is None
    for buffer in buffers.values():
        buffer.zero_()
    worker.wake_up(tags=["kv_cache"])
    assert not model.w1_canonical.any()
    worker.wake_up(tags=["weights"])
    for i, (name, buffer) in enumerate(buffers.items(), 1):
        assert model.get_buffer(name) is buffer
        assert torch.all(buffer.float() == i)

    worker.start_weight_update()
    worker.finish_weight_update()
