# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for LogprobsProcessor.

These tests exercise the truncation invariant that the MRV2 sampler relies
on: when the sampler returns a row wider than a request's own
`num_logprobs + 1` (because another request in the batch needed a wider
row), the trailing positions are populated with sentinel values
(`token_id=0`, `logprob=-inf`). LogprobsProcessor must read only the first
`num_logprobs + 1` entries so those sentinels never reach the user.
"""

import numpy as np
import pytest
import torch

from irwkv.logprobs import Logprob
from irwkv.sampling_params import SamplingParams
from irwkv.v1.engine import EngineCoreOutput, EngineCoreRequest
from irwkv.v1.engine.logprobs import LogprobsProcessor
from irwkv.v1.outputs import LogprobsLists, LogprobsTensors


def _make_processor(request_id: str = "req-0", **kwargs) -> LogprobsProcessor:
    request = EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=[1, 2],
        mm_features=None,
        sampling_params=SamplingParams(**kwargs),
        arrival_time=0.0,
        cache_salt=None,
        data_parallel_rank=None,
    )
    return LogprobsProcessor.from_new_request(None, request)


def test_drops_trailing_sentinel_columns():
    """A request that asked for 3 custom token logprobs but ended up in a
    batch padded to width 5 must not surface the trailing -inf entries."""
    processor = _make_processor(logprob_token_ids=[100, 200, 300])

    sampled = 42
    # Layout: [sampled, custom_1, custom_2, custom_3, SENTINEL, SENTINEL]
    # Use float32-exact values so cumulative_logprob compares cleanly.
    token_ids = np.array([[sampled, 100, 200, 300, 0, 0]], dtype=np.int32)
    logprobs = np.array([[-0.5, -1.0, -2.0, -3.0, -np.inf, -np.inf]], dtype=np.float32)
    ranks = np.array([1], dtype=np.int32)

    processor.update_from_output(
        EngineCoreOutput("req-0", [sampled], LogprobsLists(token_ids, logprobs, ranks))
    )

    assert len(processor.logprobs) == 1
    pos = processor.logprobs[0]
    # Exactly sampled + 3 requested tokens; trailing sentinels dropped.
    assert set(pos.keys()) == {sampled, 100, 200, 300}
    assert 0 not in pos
    assert all(np.isfinite(lp.logprob) for lp in pos.values())
    assert all(pos[i].rank is None for i in (100, 200, 300))
    # cumulative_logprob comes from the sampled token's logprob only.
    assert processor.cumulative_logprob == -0.5


@pytest.mark.parametrize("flat_logprobs", [False, True])
def test_custom_token_ranks_after_batch_reorder(flat_logprobs):
    """Only the sampled token has a known vocab rank in a custom row."""
    custom = _make_processor(
        "custom",
        logprobs=2,
        logprob_token_ids=[7, 11],
        prompt_logprobs=1,
        flat_logprobs=flat_logprobs,
    )
    topk = _make_processor("topk", logprobs=2, flat_logprobs=flat_logprobs)
    prompt = LogprobsTensors(
        torch.tensor([[2, 9]]), torch.tensor([[-3.0, -0.5]]), torch.tensor([4])
    )
    prefill = LogprobsLists(
        np.array([[7, 7, 11], [13, 7, 11]]),
        np.array([[-3.0, -3.0, -0.5], [-2.5, -0.5, -1.5]]),
        np.array([5, 3]),
    )
    decode = LogprobsLists(
        np.array([[7, 11, 7], [11, 7, 11]]),
        np.array([[-1.5, -0.5, -1.5], [-4.0, -0.5, -4.0]]),
        np.array([2, 8]),
    )
    custom.update_from_output(
        EngineCoreOutput("custom", [7], prefill.slice_request(0, 1), prompt)
    )
    topk.update_from_output(EngineCoreOutput("topk", [13], prefill.slice_request(1, 1)))
    topk.update_from_output(EngineCoreOutput("topk", [7], decode.slice_request(0, 1)))
    custom.update_from_output(
        EngineCoreOutput("custom", [11], decode.slice_request(1, 1))
    )

    assert custom.logprobs[0] == {7: Logprob(-3.0, 5), 11: Logprob(-0.5)}
    assert custom.logprobs[1] == {11: Logprob(-4.0, 8), 7: Logprob(-0.5)}
    assert custom.cumulative_logprob == -7.0
    assert custom.prompt_logprobs[1] == {2: Logprob(-3.0, 4), 9: Logprob(-0.5, 1)}
    assert topk.logprobs[0] == {
        13: Logprob(-2.5, 3),
        7: Logprob(-0.5, 1),
        11: Logprob(-1.5, 2),
    }
    assert topk.logprobs[1] == {7: Logprob(-1.5, 2), 11: Logprob(-0.5, 1)}


def test_prompt_token_id_logprobs_are_popped_once():
    """DELTA outputs carry fixed-ID prompt scores exactly once."""
    processor = _make_processor(logprobs=1)
    assert processor.pop_prompt_token_id_logprobs() is None

    processor.update_from_output(
        EngineCoreOutput(
            request_id="req-0",
            new_token_ids=[],
            prompt_token_id_logprobs=torch.tensor(
                [[-0.5, -1.5], [-2.5, -3.5]], dtype=torch.float32
            ),
        )
    )

    scores = processor.pop_prompt_token_id_logprobs()
    assert scores is not None
    assert scores.tolist() == [[-0.5, -1.5], [-2.5, -3.5]]
    assert processor.pop_prompt_token_id_logprobs() is None
