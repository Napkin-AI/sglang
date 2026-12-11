# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_vae_npu_graph import (
    TileDecodeGraphCache,
)


@dataclass(frozen=True)
class _Device:
    type: str = "npu"


@dataclass
class _Tile:
    values: tuple
    device = _Device()
    dtype = torch.bfloat16

    @property
    def shape(self):
        return (len(self.values),)

    def clone(self, **kwargs):
        return _Tile(self.values)

    def copy_(self, other, **kwargs):
        self.values = other.values


@pytest.fixture
def fake_npu(monkeypatch):
    class Backend:
        capturing = None
        capture_error = None
        capture_end_error = None

        def __init__(self):
            self.caller = SimpleNamespace(npu_stream=1, wait_stream=Mock())
            self.synchronize = Mock()

        def current_stream(self, device):
            return self.caller

        def is_current_stream_capturing(self):
            return self.capturing is not None

        def Stream(self, device):
            return SimpleNamespace(device=device, wait_stream=Mock())

        stream = staticmethod(lambda stream: nullcontext())

        class NPUGraph:
            def replay(self):
                self.run()

        @contextmanager
        def graph(self, graph, *, stream):
            if self.capture_error is not None:
                raise self.capture_error
            self.capturing = graph
            try:
                yield
            finally:
                self.capturing = None
                if self.capture_end_error is not None:
                    raise self.capture_end_error

        def eager(self, latent):
            result = _Tile(tuple(v * 2 for v in latent.values))
            if self.capturing is not None:
                self.capturing.run = lambda: result.copy_(self.eager(latent))
            return result

    backend = Backend()
    monkeypatch.setattr(torch, "npu", backend, raising=False)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device: False)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: nullcontext())
    return backend


def test_replay_updates_inputs_without_overwriting_previous_tile(fake_npu):
    cache = TileDecodeGraphCache()
    decoder = SimpleNamespace(_rotary_pos_emb_cache=None)
    cache.decode(fake_npu.eager, _Tile((1, 2)), decoder, allow_capture=False)
    assert (cache.captures, cache.replays) == (0, 0)
    first = cache.decode(fake_npu.eager, _Tile((1, 2)), decoder)
    second = cache.decode(fake_npu.eager, _Tile((3, 4)), decoder, allow_capture=False)

    assert first.values == (2, 4)
    assert second.values == (6, 8)
    assert (cache.captures, cache.replays) == (1, 2)

    fake_npu.caller.npu_stream = 2
    assert cache.decode(fake_npu.eager, _Tile((5, 6)), decoder).values == (10, 12)
    assert (cache.captures, cache.replays) == (2, 3)

    cache.clear()
    fake_npu.synchronize.assert_called_once_with(_Device())
    cache.decode(fake_npu.eager, _Tile((7, 8)), decoder)
    assert (cache.captures, cache.replays) == (3, 4)


def test_unsupported_bucket_runs_eager_and_device_errors_surface(fake_npu):
    cache = TileDecodeGraphCache()
    decoder = SimpleNamespace(_rotary_pos_emb_cache=None)

    fake_npu.capture_error = RuntimeError("operator not supported by graph capture")
    assert cache.decode(fake_npu.eager, _Tile((2,)), decoder).values == (4,)
    fake_npu.capture_error = RuntimeError("device error")

    assert cache.decode(fake_npu.eager, _Tile((3,)), decoder).values == (6,)
    with pytest.raises(RuntimeError, match="device error"):
        cache.decode(fake_npu.eager, _Tile((3, 4)), decoder)
    assert (cache.captures, cache.replays) == (0, 0)


def test_unjoined_stream_capture_end_only_disables_the_failed_bucket(fake_npu):
    cache = TileDecodeGraphCache()
    decoder = SimpleNamespace(_rotary_pos_emb_cache=None)
    fake_npu.capture_end_error = RuntimeError(
        "capture_end: endCaptureErr, error code is 107025; "
        "capture model contains a stream that was not joined to the origin stream"
    )
    assert cache.decode(fake_npu.eager, _Tile((2,)), decoder).values == (4,)
    assert not fake_npu.is_current_stream_capturing()
    fake_npu.capture_end_error = RuntimeError("capture_end: error code is 107025")
    assert cache.decode(fake_npu.eager, _Tile((3,)), decoder).values == (6,)
    with pytest.raises(RuntimeError, match="107025"):
        cache.decode(fake_npu.eager, _Tile((3, 4)), decoder)
    assert (cache.captures, cache.replays) == (0, 0)
