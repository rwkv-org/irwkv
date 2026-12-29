# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("CUDA required for sampler flag tests", allow_module_level=True)

from irwkv.sampling_params import SamplingParams
from irwkv.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from irwkv.v1.worker.gpu.model_states.rwkv import RwkvSampler
from irwkv.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcessor,
)
from irwkv.v1.worker.gpu.sample.sampler import Sampler
from irwkv.v1.worker.gpu.states import RequestState

DEVICE = torch.device("cuda")
VOCAB_SIZE = 128


class MockReasoningConfig:
    reasoning_start_token_ids = [90]
    reasoning_end_token_ids = [91]
    natural_reasoning_end_token_ids = [91]


def _make_sampler(
    custom_logits_processors: Sequence[LogitsProcessor] = (),
    vocab_size: int = VOCAB_SIZE,
) -> Sampler:
    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=16,
        vocab_size=vocab_size,
        device=DEVICE,
    )
    return Sampler(
        irwkv_config=SimpleNamespace(
            reasoning_config=MockReasoningConfig(), speculative_config=None
        ),
        max_num_reqs=4,
        vocab_size=vocab_size,
        device=DEVICE,
        req_states=req_states,
        custom_logits_processors=custom_logits_processors,
    )


@pytest.mark.parametrize(
    ("sampling_params", "expected"),
    [
        pytest.param(SamplingParams(), False, id="defaults"),
        pytest.param(SamplingParams(temperature=0.0), False, id="greedy"),
        pytest.param(
            SamplingParams(thinking_token_budget=3), True, id="thinking-budget"
        ),
        pytest.param(SamplingParams(logit_bias={1: 1.0}), True, id="logit-bias"),
        pytest.param(SamplingParams(frequency_penalty=0.1), True, id="penalty"),
        pytest.param(SamplingParams(_bad_words_token_ids=[[1]]), True, id="bad-words"),
        pytest.param(SamplingParams(temperature=0.7), True, id="temperature"),
        pytest.param(SamplingParams(min_p=0.1), True, id="min-p"),
        pytest.param(SamplingParams(top_k=10), True, id="top-k"),
        pytest.param(SamplingParams(top_p=0.9), True, id="top-p"),
        pytest.param(
            SamplingParams.for_sampler_warmup(), True, id="all-logits-processors"
        ),
    ],
)
def test_logits_processing_cache_matches_request_features(
    sampling_params: SamplingParams, expected: bool
):
    sampler = _make_sampler()
    sampler.add_request(3, sampling_params=sampling_params)

    assert sampler.needs_logits_processing[3] == expected


def test_logits_processing_cache_is_overwritten_when_slot_is_reused():
    sampler = _make_sampler()
    sampler.add_request(3, SamplingParams.for_sampler_warmup())
    sampler.add_request(3, SamplingParams())

    assert not sampler.needs_logits_processing[3]


class _GateProcessor(LogitsProcessor):
    """Reports a fixed admission decision from add_request()."""

    def __init__(self, admitted: bool):
        self.admitted = admitted

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        return self.admitted

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        raise AssertionError("the pipeline never runs in this test")


@pytest.mark.parametrize("admitted", [True, False])
def test_custom_processor_add_request_gates_pipeline_flag(admitted: bool):
    """A custom processor's add_request() return value is OR-ed into the
    per-request needs_logits_processing flag."""
    sampler = _make_sampler(custom_logits_processors=[_GateProcessor(admitted)])
    sampler.add_request(3, SamplingParams())

    assert sampler.needs_logits_processing[3] == admitted


def test_logits_processing_cache_only_checks_active_requests():
    sampler = _make_sampler()
    sampler.add_request(0, SamplingParams(temperature=0.0))
    sampler.add_request(2, SamplingParams.for_sampler_warmup())

    sampling_only = np.array([0], dtype=np.int32)
    with_processing = np.array([0, 2], dtype=np.int32)

    assert not np.any(sampler.needs_logits_processing[sampling_only])
    assert np.any(sampler.needs_logits_processing[with_processing])


@pytest.mark.parametrize("mode", ["raw_logprobs", "processed_logprobs"])
def test_rwkv_sampled_logprobs_match_fused_head_ce(mode):
    import flashrwkv2

    generator = torch.Generator(device=DEVICE).manual_seed(123)
    hidden = torch.randn(
        4, 1, 128, device=DEVICE, dtype=torch.bfloat16, generator=generator
    )
    weight = torch.empty(4096, 128, device=DEVICE, dtype=torch.bfloat16)
    weight.normal_(std=0.1, generator=generator)
    logits = flashrwkv2.pretrain_head_linear_bf16(hidden[:, 0], weight)
    sampler = RwkvSampler(_make_sampler(vocab_size=4096), torch.nn.Identity(), False)
    sampler.logprobs_mode = mode
    batch = InputBatch.make_dummy(4, 4, InputBuffers(4, 4, DEVICE))
    for slot, req_id in enumerate(batch.req_ids):
        sampler.stage_request(slot, req_id)
        sampler.add_request(slot, SamplingParams(seed=slot, top_k=-1, logprobs=0))
    sampler.apply_staged_writes()

    output = sampler(logits, batch)
    loss = flashrwkv2.pretrain_head_ce_bf16(hidden, weight, output.sampled_token_ids)
    assert output.logprobs_tensors is not None
    assert torch.equal(output.logprobs_tensors.logprobs, -loss)


def test_rwkv_mixed_processed_logprobs_use_masked_logits_and_rapid_support():
    import flashrwkv2

    sampler = RwkvSampler(_make_sampler(), torch.nn.Identity(), False)
    sampler.logprobs_mode = "processed_logprobs"
    batch = InputBatch.make_dummy(4, 4, InputBuffers(4, 4, DEVICE))
    batch.idx_mapping_np[:] = [2, 3, 0, 1]
    batch.idx_mapping.copy_(torch.from_numpy(batch.idx_mapping_np))
    params = [
        SamplingParams(allowed_token_ids=[0, 1, 2], logprob_token_ids=[1, 3]),
        SamplingParams(top_k=1, logprobs=1),
        SamplingParams(temperature=0.5),
        SamplingParams(top_k=-1, logprobs=2),
    ]
    for row, param in enumerate(params):
        slot = int(batch.idx_mapping_np[row])
        sampler.stage_request(slot, batch.req_ids[row])
        sampler.add_request(slot, param)
    sampler.apply_staged_writes()

    logits = torch.arange(4 * VOCAB_SIZE, device=DEVICE, dtype=torch.float32)
    logits = logits.view(4, -1) / 16 + 1024
    masked = logits[[0, 3]]
    masked[0, 3:] = -torch.inf
    output = sampler(logits, batch)
    result = output.logprobs_tensors
    assert result is not None
    ids = result.logprob_token_ids[[0, 3]]
    assert torch.equal(ids[:, 0], output.sampled_token_ids[[0, 3], 0])
    assert ids[:, 1:].tolist() == [[1, 3], [VOCAB_SIZE - 1, VOCAB_SIZE - 2]]
    maximum, logsum = flashrwkv2.pretrain_head_logprob_stats(masked)
    expected = (masked.gather(1, ids) - maximum[:, None]) - logsum[:, None]
    assert torch.equal(result.logprobs[[0, 3]], expected)
    assert output.sampled_token_ids[1, 0] == VOCAB_SIZE - 1
    assert result.logprobs[1].tolist() == [0.0, 0.0, -torch.inf]
