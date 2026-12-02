# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Annotated, Literal

from pydantic import Field

from .utils import config


@config
class SpeculativeConfig:
    """Configuration for a target-dependent draft model."""

    model: str = ""
    """Hugging Face model ID or path to the draft checkpoint."""
    num_speculative_tokens: Annotated[int, Field(ge=1, le=7)] = 1
    """Maximum number of draft tokens per request and step."""
    method: Literal["eagle", "eagle3", "mtp"] = "eagle3"
    """Draft model architecture."""
    draft_sample_method: Literal["greedy", "probabilistic"] = "greedy"
    """How to sample proposals from the draft model."""
