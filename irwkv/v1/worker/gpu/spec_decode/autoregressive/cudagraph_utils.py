# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable

import torch


class SpeculativeCudaGraph:
    """Capture speculative work with the active request and token counts zeroed."""

    def __init__(self, device: torch.device, forward: Callable, pool) -> None:
        current = torch.cuda.current_stream(device)
        capture_stream = torch.cuda.Stream(device=device)
        capture_stream.wait_stream(current)
        with torch.cuda.stream(capture_stream):
            forward()
        current.wait_stream(capture_stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=capture_stream, pool=pool):
            self.output = forward()

    def replay(self):
        self.graph.replay()
        return self.output
