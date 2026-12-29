# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import irwkv.v1.worker.gpu.model_runner as gpu_model_runner_module
from irwkv.platforms.interface import Platform
from irwkv.utils.gc_utils import freeze_gc_for_cudagraph_capture
from irwkv.v1.attention.backend import MultipleOf
from irwkv.v1.worker.block_table import (
    MultiGroupBlockTable,
    SlotMappingMode,
    get_block_table_width,
)
from irwkv.v1.worker.gpu.model_runner import GPUModelRunner
from irwkv.v1.worker.utils import select_common_block_size


@pytest.mark.parametrize("gc_initially_enabled", [True, False])
def test_freeze_gc_disables_and_restores_automatic_gc(
    monkeypatch: pytest.MonkeyPatch,
    gc_initially_enabled: bool,
):
    monkeypatch.setenv("IRWKV_ENABLE_CUDAGRAPH_GC", "0")
    original_gc_state = gc.isenabled()
    try:
        if gc_initially_enabled:
            gc.enable()
        else:
            gc.disable()

        with (
            pytest.raises(RuntimeError, match="capture failed"),
            freeze_gc_for_cudagraph_capture(),
        ):
            assert not gc.isenabled()
            raise RuntimeError("capture failed")

        assert gc.isenabled() is gc_initially_enabled
    finally:
        if original_gc_state:
            gc.enable()
        else:
            gc.disable()


def _make_mock_backend_for_kernel_block_size(
    supported_sizes: list[int | MultipleOf],
):
    class _MockBackend:
        @staticmethod
        def get_name():
            return "MOCK"

        @staticmethod
        def get_supported_kernel_block_sizes(kv_cache_spec=None):
            return supported_sizes

    return _MockBackend()


def test_select_common_block_size_prefers_manager_block_size():
    backend_a = _make_mock_backend_for_kernel_block_size([MultipleOf(32)])
    backend_b = _make_mock_backend_for_kernel_block_size([64, MultipleOf(16)])

    selected_size = select_common_block_size(128, [backend_a, backend_b])
    assert selected_size == 128


def test_select_common_block_size_uses_largest_shared_int():
    backend_a = _make_mock_backend_for_kernel_block_size([128, 64])
    backend_b = _make_mock_backend_for_kernel_block_size([64, 32])

    selected_size = select_common_block_size(256, [backend_a, backend_b])
    assert selected_size == 64


def test_select_common_block_size_without_active_backends_uses_manager_size():
    assert select_common_block_size(256, []) == 256


def test_select_common_block_size_no_valid_option():
    backend_a = _make_mock_backend_for_kernel_block_size([64])
    backend_b = _make_mock_backend_for_kernel_block_size([MultipleOf(16)])

    with pytest.raises(ValueError):
        select_common_block_size(48, [backend_a, backend_b])


def _mock_backend(supported: list, *, exact: bool = False):
    """Backend accepting multiples of ``supported``, or only those exact sizes
    when ``exact`` (as CPU_MLA does)."""
    from irwkv.v1.attention.backend import AttentionBackend

    class _MockBackendCls(AttentionBackend):
        @staticmethod
        def get_name() -> str:
            return "MOCK_EXACT" if exact else "MOCK"

        @staticmethod
        def get_supported_kernel_block_sizes(kv_cache_spec=None):
            return list(supported)

        if exact:

            @classmethod
            def supports_block_size(cls, block_size: int | None) -> bool:
                return block_size is None or block_size in supported

    return _MockBackendCls


@pytest.mark.parametrize(
    "backends,expected",
    [
        # A lone backend keeps the default; MultipleOf(8) makes a
        # minimum-based regression return 8 instead of 16.
        ([[MultipleOf(8)]], 16),
        # Sparse-MLA main backend (32 or 64) beside an indexer supporting only
        # 64: the main backend alone picks 32, which the indexer rejects at
        # select_common_block_size time.
        ([[32, 64], [64]], 64),
        ([[32, 64]], 32),
        # Neither divides the other, so only the LCM satisfies both.
        ([[32], [48]], 96),
    ],
)
def test_preferred_block_size_satisfies_every_backend(backends, expected):
    classes = [_mock_backend(s) for s in backends]
    assert Platform._preferred_block_size_for_backends(classes, 16, None) == expected


def test_preferred_block_size_searches_past_an_exact_size_backend():
    # Extending greedily picks lcm(16, 32) = 32, which the exact backend
    # rejects; 96 is accepted by both.
    classes = [_mock_backend([16, 96], exact=True), _mock_backend([MultipleOf(32)])]
    assert Platform._preferred_block_size_for_backends(classes, 16, None) == 96


def test_preferred_block_size_rejects_backends_with_no_common_size():
    classes = [_mock_backend([16], exact=True), _mock_backend([MultipleOf(64)])]
    with pytest.raises(ValueError, match="share no supported KV cache block size"):
        Platform._preferred_block_size_for_backends(classes, 16, None)


@pytest.mark.parametrize("cpu", [False, True])
def test_alignment_rejected_by_a_sibling_backend_raises(monkeypatch, cpu):
    # Alignment that lands on a size an exact-size sibling rejects must fail
    # here, not later in select_common_block_size().
    backends = [_mock_backend([MultipleOf(16)]), _mock_backend([16], exact=True)]
    monkeypatch.setattr(
        Platform, "_find_non_ssm_backends", classmethod(lambda cls, c: backends)
    )

    def bump(cls, irwkv_config, backend_cls):
        irwkv_config.cache_config.block_size = 32

    monkeypatch.setattr(Platform, "_align_hybrid_block_size", classmethod(bump))
    cache_config = SimpleNamespace(
        block_size=16, user_specified_block_size=True, kv_cache_dtype_skip_layers=None
    )
    irwkv_config = SimpleNamespace(
        cache_config=cache_config, model_config=SimpleNamespace(is_hybrid=True)
    )
    from irwkv.platforms.cpu import CpuPlatform  # overrides the method; must check too

    platform = CpuPlatform if cpu else Platform
    with pytest.raises(ValueError, match="MOCK_EXACT"):
        platform.update_block_size_for_backend(irwkv_config)


def test_reload_weights_path_replaces_object_storage_source(monkeypatch):
    # An engine started from an object-storage URI keeps that URI in
    # model_config.model_weights, which the runai_streamer loader prefers over
    # model_config.model. A new weights_path must replace it, or the loader
    # silently re-streams the original checkpoint.
    loader = Mock()
    loader.get_all_weights.return_value = iter(())
    monkeypatch.setattr(gpu_model_runner_module, "get_model_loader", lambda _: loader)
    monkeypatch.setattr(gpu_model_runner_module, "start_reload", Mock())
    monkeypatch.setattr(gpu_model_runner_module, "finish_reload", Mock())

    runner = Mock()
    runner.model_config = SimpleNamespace(
        model="/tmp/pulled-config-files",
        model_weights="s3://bucket/original",
        revision="abc123",
        quantization=None,
    )
    runner.get_model.return_value.named_parameters.return_value = []
    runner.get_model.return_value.load_weights.return_value = None

    GPUModelRunner.reload_weights(runner, weights_path="org/new-model")

    loader.get_all_weights.assert_called_once_with(
        runner.model_config, runner.get_model.return_value
    )
    cfg = runner.model_config
    assert (cfg.model, cfg.model_weights, cfg.revision) == ("org/new-model", "", None)


@pytest.fixture
def grammar_runner(monkeypatch):
    from irwkv.v1.worker.gpu.model_states.rwkv import RwkvModelState
    from irwkv.v1.worker.gpu.sample import logprob

    def ranks(out, logits, stride, sampled, *args, **kwargs):
        out.copy_((logits >= logits.gather(1, sampled[:, None])).sum(1))

    def mask(logits, batch, req_ids, bitmask):
        for req_id, bits in zip(req_ids, bitmask, strict=True):
            row = batch.cu_num_logits_np[batch.req_ids.index(req_id)]
            allowed = int(bits[0]) >> torch.arange(logits.size(1)) & 1
            logits[row, allowed == 0] = -torch.inf

    monkeypatch.setattr("irwkv.utils.torch_utils.PIN_MEMORY", False)
    monkeypatch.setattr(
        logprob, "_ranks_kernel", {(1,): ranks, (2,): ranks, (3,): ranks}
    )
    monkeypatch.setattr(
        logprob,
        "compute_token_logprobs",
        lambda logits, ids: logits.log_softmax(-1).gather(1, ids),
    )
    runner = object.__new__(GPUModelRunner)
    runner.batch_sharder = None
    runner.model = SimpleNamespace(compute_logits=lambda hidden: hidden)
    runner.model_state = object.__new__(RwkvModelState)
    runner.structured_outputs_worker = SimpleNamespace(apply_grammar_bitmask=mask)
    runner.model_state.structured_outputs_worker = runner.structured_outputs_worker
    return runner


@pytest.mark.parametrize(
    ("mode", "structured_only"),
    [
        ("raw_logits", False),
        ("raw_logprobs", False),
        ("raw_logprobs", True),
        ("processed_logprobs", False),
        (None, False),
    ],
)
def test_rwkv_grammar_preserves_raw_scores(
    monkeypatch, grammar_runner, mode, structured_only
):
    from irwkv.v1.core.sched.output import GrammarOutput
    from irwkv.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from tests.models.rwkv.test_rwkv import _cpu_rapid_sampler

    batch = InputBatch.make_dummy(3, 3, InputBuffers(3, 3, torch.device("cpu")))
    batch.idx_mapping_np[:] = [2, 0, 1]
    batch.idx_mapping.copy_(torch.from_numpy(batch.idx_mapping_np))
    sampler = _cpu_rapid_sampler(monkeypatch, [1, 1, 1])
    sampler._sampling_graphs = {}
    sampler.logprobs_mode = mode or "raw_logprobs"
    sampler._canonical_sampling.fill(True)
    sampler._needs_logprobs[1:] = mode is not None
    if structured_only:
        sampler._needs_logprobs[2] = False
        sampler.needs_logits_processing[1] = True
        sampler._logit_bias_state = SimpleNamespace(
            apply=lambda logits, ctx: logits.add_(torch.tensor([0.25, 0.0, 0.0]))
        )
        sampler._bad_words_state = SimpleNamespace(apply=lambda logits, ctx: logits)
        sampler.thinking_budget_state = SimpleNamespace(apply=lambda logits, ctx: None)
    sampler.get_logprobs_dims = lambda slots: (1, 0) if mode else None
    sampler.logprob_token_ids_state = None
    sampler._penalty_decay = SimpleNamespace(gpu=torch.ones(3))
    sampler._rapid_penalties = sampler._rapid_sampling_states = None
    sampler._sample = lambda logits, *args, **kwargs: logits.argmax(-1)

    runner = grammar_runner
    runner.model_state._sampler = runner.sampler = sampler
    raw = torch.tensor([[0.0, 3.0, 1.0], [1.0, 2.0, 4.0], [2.0, 4.0, 3.0]])
    grammar = GrammarOutput(batch.req_ids[1:], np.ones((2, 1), dtype=np.int32))
    output, _, _ = runner.sample(raw, batch, grammar)
    assert output.sampled_token_ids[:, 0].tolist() == [1, 0, 0]
    result = output.logprobs_tensors
    if mode is None:
        assert result is None
        return
    if mode == "processed_logprobs":
        raw[2, 1:] = -torch.inf
    expected = raw if mode == "raw_logits" else raw.log_softmax(-1)
    assert result is not None
    if not structured_only:
        torch.testing.assert_close(result.logprobs[0, 0], expected[0, 1])
    torch.testing.assert_close(result.logprobs[2, 0], expected[2, 0])
    assert result.logprob_token_ids[2, 1] == raw[2].argmax()
    assert result.selected_token_ranks[2] == (1 if mode == "processed_logprobs" else 3)


@pytest.mark.parametrize("drafts", [0, 1], ids=["zero-draft", "mixed-draft"])
@pytest.mark.parametrize("mode", ["raw_logprobs", "raw_logits", "processed_logprobs"])
def test_eagle_grammar_scores(monkeypatch, grammar_runner, drafts, mode):
    from irwkv.platforms.cpu import CpuPlatform
    from irwkv.sampling_params import SamplingParams
    from irwkv.v1.core.sched.output import GrammarOutput
    from irwkv.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from irwkv.v1.worker.gpu.sample import sampler
    from irwkv.v1.worker.gpu.spec_decode import rejection_sampler as rejection
    from irwkv.v1.worker.gpu.states import RequestState

    def reject(logits, draft_logits, inputs, cu, *args, **kwargs):
        counts = cu.diff()
        tokens = torch.zeros(len(counts), 2, dtype=torch.long)
        tokens[torch.arange(2) < counts[:, None]] = logits.argmax(-1)
        return tokens, counts

    def flatten(flat, tokens, stride, counts, *args, **kwargs):
        flat.copy_(tokens[torch.arange(2) < counts[:, None]])

    monkeypatch.setattr("irwkv.platforms.current_platform", CpuPlatform())
    monkeypatch.setattr(
        "irwkv.v1.worker.gpu.buffer_utils.is_uva_available", lambda: False
    )
    monkeypatch.setattr(sampler, "gumbel_sample", lambda x, *a, **kw: x.argmax(-1))
    monkeypatch.setattr(
        rejection, "gather_draft_sampled", lambda ids, pos, *a: (ids, pos)
    )
    monkeypatch.setattr(rejection, "rejection_sample", reject)
    monkeypatch.setattr(
        rejection, "_flatten_sampled_kernel", {(1,): flatten, (2,): flatten}
    )
    monkeypatch.setattr(rejection, "get_max_chunk_logits", lambda _: 2)
    for module in (sampler, rejection):
        monkeypatch.setattr(
            module,
            "get_num_sampled_and_rejected",
            lambda n, seq, cu, *a: (n, cu.diff() - n),
        )

    device = torch.device("cpu")
    config = SimpleNamespace(
        reasoning_config=None,
        speculative_config=object(),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="rwkv7s")),
    )
    runner = grammar_runner
    runner.model_state._sampler = None
    runner.sampler = sampler.Sampler(
        config, 3, 3, device, RequestState(3, 8, 4, 3, device), logprobs_mode=mode
    )
    runner.speculator = SimpleNamespace(draft_logits=None)
    runner.rejection_sampler = rejection.RejectionSampler(runner.sampler, 1)
    batch = InputBatch.make_dummy(3, 3 + drafts, InputBuffers(3, 4, device))
    batch.idx_mapping_np[:] = [2, 0, 1]
    batch.idx_mapping.copy_(torch.from_numpy(batch.idx_mapping_np))
    for slot in batch.idx_mapping_np:
        runner.sampler.add_request(slot, SamplingParams(logprobs=1 if slot else None))
    raw = torch.tensor([[0.0, 3.0, 1.0], [1.0, 2.0, 4.0], [0.0, 1.0, 2.0]])
    if drafts:
        # A draft on the ordinary request moves both grammar rows to chunk two.
        batch.num_draft_tokens = 1
        batch.num_scheduled_tokens[:] = [2, 1, 1]
        batch.logits_indices = torch.arange(4)
        batch.cu_num_logits_np[:] = [0, 2, 3, 4]
        batch.cu_num_logits.copy_(torch.from_numpy(batch.cu_num_logits_np))
        batch.expanded_idx_mapping = batch.idx_mapping[[0, 0, 1, 2]]
        batch.expanded_local_pos = torch.tensor([0, 1, 0, 0])
        raw = torch.cat((raw[:1], torch.tensor([[1.0, 2.0, 0.0]]), raw[1:]))
    grammar = GrammarOutput(batch.req_ids[1:], np.ones((2, 1), dtype=np.int32))
    output, counts, _ = runner.sample(raw, batch, grammar)
    assert counts.tolist() == [1 + drafts, 1, 1]
    assert output.sampled_token_ids[:, 0].tolist() == [1, 0, 0]
    result = output.logprobs_tensors
    assert result is not None
    if drafts:
        assert result.cu_num_generated_tokens == [0, 2, 3, 4]
        assert output.sampled_token_ids[0, 1] == 1
    if mode == "processed_logprobs":
        raw[-1, 1:] = -torch.inf
    expected = raw if mode == "raw_logits" else raw.log_softmax(-1)
    torch.testing.assert_close(result.logprobs[-1, 0], expected[-1, 0])
    torch.testing.assert_close(result.logprobs[0, 0], expected[0, 1])
    assert result.logprob_token_ids[-1, 1] == raw[-1].argmax()
    assert result.selected_token_ranks[-1] == (1 if mode == "processed_logprobs" else 3)


def test_v2_runner_snapshots_late_interleave_adjustment(monkeypatch):
    from irwkv.v1.worker.gpu import model_runner as v2_model_runner_module

    runner = object.__new__(v2_model_runner_module.GPUModelRunner)
    runner.parallel_config = SimpleNamespace(cp_kv_cache_interleave_size=16)
    runner.cp_interleave = 1

    class StopInitialization(Exception):
        pass

    monkeypatch.setattr(
        v2_model_runner_module,
        "deepcopy",
        Mock(side_effect=StopInitialization),
    )

    with pytest.raises(StopInitialization):
        runner.initialize_kv_cache(SimpleNamespace())

    assert runner.cp_interleave == 16


def test_get_block_table_width_aligns_to_128_tokens():
    assert get_block_table_width(1875, 64) == 1876


def test_mamba_state_table_width_is_not_aligned():
    block_tables = MultiGroupBlockTable(
        max_num_reqs=1,
        max_num_batched_tokens=1,
        pin_memory=False,
        device=torch.device("cpu"),
        block_sizes=[39664],
        max_num_blocks=[1],
        slot_mapping_modes=[SlotMappingMode.NONE],
    )

    assert block_tables[0].max_num_blocks_per_req == 1
