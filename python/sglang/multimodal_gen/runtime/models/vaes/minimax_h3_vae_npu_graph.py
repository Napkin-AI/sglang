# SPDX-License-Identifier: Apache-2.0
"""Rank-local NPUGraph replay for MiniMax H3 VAE tile forwards."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Each bucket owns a private graph pool and can replay in any order.
_MAX_BUCKETS = 8


@dataclass
class _TileGraph:
    graph: torch.npu.NPUGraph
    input: torch.Tensor
    output: torch.Tensor
    rotary_cache: tuple | None


class TileDecodeGraphCache:
    def __init__(self) -> None:
        self._entries: dict[tuple, _TileGraph | None] = {}
        self._capture_stream = None
        self.captures = 0
        self.replays = 0

    def clear(self) -> None:
        if any(self._entries.values()):
            # An earlier request can still be copying a graph-owned output.
            torch.npu.synchronize(self._capture_stream.device)
        self._entries.clear()
        self._capture_stream = None

    def decode(
        self, eager, latent: torch.Tensor, decoder, *, allow_capture: bool = True
    ) -> torch.Tensor:
        npu = getattr(torch, "npu", None)
        if (
            latent.device.type != "npu"
            or not all(
                hasattr(npu, name)
                for name in ("NPUGraph", "graph", "is_current_stream_capturing")
            )
            or npu.is_current_stream_capturing()
        ):
            return eager(latent)

        caller = npu.current_stream(latent.device)
        autocast = torch.is_autocast_enabled("npu")
        dtype = torch.get_autocast_dtype("npu") if autocast else None
        key = (latent.device, latent.shape, latent.dtype, dtype, caller.npu_stream)

        if (
            key not in self._entries
            and allow_capture
            and len(self._entries) < _MAX_BUCKETS
        ):
            static_input = latent.clone(memory_format=torch.contiguous_format)
            if self._capture_stream is None:
                self._capture_stream = npu.Stream(device=latent.device)
            capture = self._capture_stream
            capture.wait_stream(caller)
            # Prime RoPE and operator workspaces before recording. Keep the
            # RoPE tensors alive even when another tile shape replaces the cache.
            with (
                npu.stream(capture),
                torch.autocast(
                    "npu", enabled=autocast, dtype=dtype, cache_enabled=False
                ),
            ):
                eager(static_input)
                rotary_cache = decoder._rotary_pos_emb_cache
                graph = npu.NPUGraph()
                try:
                    with npu.graph(graph, stream=capture):
                        static_output = eager(static_input)
                except RuntimeError as error:
                    if (
                        not (
                            _unsupported_capture(error)
                            or _unjoined_capture_stream(error)
                        )
                        or npu.is_current_stream_capturing()
                    ):
                        raise
                    self._entries[key] = None
                    logger.warning(
                        "MiniMax H3 VAE graph unavailable for %s: %s", key, error
                    )
                else:
                    self._entries[key] = _TileGraph(
                        graph, static_input, static_output, rotary_cache
                    )
                    self.captures += 1
                    logger.info("MiniMax H3 VAE captured NPU graph for %s", key)
            caller.wait_stream(capture)
        else:
            entry = self._entries.get(key)
            if entry is not None:
                entry.input.copy_(latent, non_blocking=True)

        entry = self._entries.get(key)
        if entry is None:
            return eager(latent)
        try:
            entry.graph.replay()
        except RuntimeError as error:
            if not _unsupported_capture(error):
                raise
            self._entries[key] = None
            logger.warning(
                "MiniMax H3 VAE graph replay unavailable for %s: %s", key, error
            )
            return eager(latent)
        self.replays += 1
        # The tile assembler can keep several results until the gather.
        return entry.output.clone()


def _unsupported_capture(error: RuntimeError) -> bool:
    if isinstance(error, torch.OutOfMemoryError):
        return False
    message = str(error).lower()
    if any(
        fatal in message for fatal in ("device error", "aicore error", "out of memory")
    ):
        return False
    return isinstance(error, NotImplementedError) or any(
        reason in message
        for reason in ("not support", "unsupported", "not implemented")
    )


def _unjoined_capture_stream(error: RuntimeError) -> bool:
    # CANN 107025 also covers other failures. Only this capture-end rejection
    # can use the existing eager bucket fallback.
    message = str(error).lower()
    return (
        "capture_end" in message
        and "107025" in message
        and "stream that was not joined to the origin" in message
    )
