"""PipelineUpscalerEngine fail-soft behaviour (no weights, no GPU)."""

from __future__ import annotations

import numpy as np

from app.processors.pytorch_extras.pipeline_upscaler.engine import PipelineUpscalerEngine


def test_apply_returns_input_when_disabled():
    engine = PipelineUpscalerEngine()
    frame = np.zeros((16, 24, 3), dtype=np.uint8)
    out = engine.apply_bgr(frame, {"PipelineUpscalerEnableToggle": False})
    assert out is frame


def test_apply_returns_input_when_enabled_but_not_loaded():
    engine = PipelineUpscalerEngine()
    frame = np.full((16, 24, 3), 7, dtype=np.uint8)
    out = engine.apply_bgr(
        frame,
        {
            "PipelineUpscalerEnableToggle": True,
            "PipelineUpscalerTypeSelection": "FlashVSR Tiny",
        },
    )
    assert np.array_equal(out, frame)


def test_apply_oom_keeps_target_scale():
    class _Boom:
        is_loaded = True

        def upscale_bgr(self, *args, **kwargs):
            raise RuntimeError("CUDA out of memory")

    engine = PipelineUpscalerEngine()
    engine._backend = _Boom()
    engine._backend_kind = "flashvsr"
    engine._loaded_type = "FlashVSR Tiny"
    frame = np.full((8, 10, 3), 3, dtype=np.uint8)
    out = engine.apply_bgr(
        frame,
        {
            "PipelineUpscalerEnableToggle": True,
            "PipelineUpscalerTypeSelection": "FlashVSR Tiny",
            "PipelineUpscalerScaleSelection": "4x",
        },
    )
    assert out.shape == (32, 40, 3)


def test_apply_oom_keeps_1x_for_hypir():
    class _Boom:
        is_loaded = True

        def upscale_bgr(self, *args, **kwargs):
            raise RuntimeError("CUDA out of memory")

    engine = PipelineUpscalerEngine()
    engine._backend = _Boom()
    engine._backend_kind = "hypir"
    engine._loaded_type = "HYPIR SD2"
    frame = np.full((8, 10, 3), 3, dtype=np.uint8)
    out = engine.apply_bgr(
        frame,
        {
            "PipelineUpscalerEnableToggle": True,
            "PipelineUpscalerTypeSelection": "HYPIR SD2",
            "PipelineUpscalerScaleSelection": "1x",
        },
    )
    assert out.shape == (8, 10, 3)
    assert np.array_equal(out, frame)


def test_drop_unusable_flash_attn_stub():
    import sys
    import types

    previous = sys.modules.get("flash_attn")
    stub = types.ModuleType("flash_attn")
    stub.flash_attn_func = None
    sys.modules["flash_attn"] = stub
    try:
        from app.processors.pytorch_extras.pipeline_upscaler.flashvsr_backend import (
            _drop_unusable_flash_attn,
        )

        _drop_unusable_flash_attn()
        leftover = sys.modules.get("flash_attn")
        assert leftover is not stub
        if leftover is not None:
            assert callable(getattr(leftover, "flash_attn_func", None))
    finally:
        if previous is None:
            sys.modules.pop("flash_attn", None)
        else:
            sys.modules["flash_attn"] = previous


def test_flashvsr_lq_hw_equals_pipe_hw():
    """PixelShuffle 16 vs DiT /16: LQ tensor must not be 1/4 of height/width."""
    from app.processors.pytorch_extras.pipeline_upscaler.flashvsr_backend import (
        flashvsr_aligned_hw,
    )

    lq_h, lq_w = flashvsr_aligned_hw(272, 288)
    pipe_h, pipe_w = lq_h, lq_w
    assert (lq_h, lq_w) == (pipe_h, pipe_w)
    assert lq_h % 128 == 0 and lq_w % 128 == 0
    # The failing call used height=lq*4, which is 16× more DiT tokens.
    assert pipe_h * pipe_w != (272 * 4) * (288 * 4)


def test_flashvsr_working_size_is_the_output_size_when_it_fits():
    from app.processors.pytorch_extras.pipeline_upscaler.flashvsr_backend import (
        FlashVSRBackend,
        flashvsr_aligned_hw,
    )

    size = FlashVSRBackend._working_hw
    assert size(480, 640, 640 * 768) == (480, 640)
    h, w = size(1080, 1920, 640 * 768)
    canvas_h, canvas_w = flashvsr_aligned_hw(h, w)
    assert canvas_h * canvas_w <= 640 * 768
    assert abs(w / h - 1920 / 1080) < 0.02


def _fake_flashvsr():
    """Backend whose model behaves like the real one: 25 frames in, first 21 out."""
    import torch

    from app.processors.pytorch_extras.pipeline_upscaler.flashvsr_backend import (
        FlashVSRBackend,
    )

    backend = FlashVSRBackend()
    backend.device = "cpu"
    backend.dtype = torch.float32
    seen = []

    def pipe(*, LQ_video, height, width, **_):
        assert LQ_video.shape == (1, 3, 25, height, width)
        seen.append((height, width))
        return LQ_video[0, :, :21]

    backend.pipe = pipe
    return backend, seen


def test_flashvsr_returns_the_frame_it_was_given():
    backend, _ = _fake_flashvsr()
    for value in range(0, 250, 8):
        frame = np.full((40, 60, 3), value, np.uint8)
        out = backend.upscale_bgr(frame, scale=2)
        assert out.shape == (80, 120, 3)
        assert abs(int(out.mean()) - value) <= 1


def test_flashvsr_budget_follows_free_vram_without_flickering():
    from app.processors.pytorch_extras.pipeline_upscaler.flashvsr_backend import (
        FlashVSRBackend,
    )

    backend = FlashVSRBackend()
    free = [10.0]
    backend._cuda_free_gb = lambda: free[0]
    big, other = (768, 1024), (720, 960)
    assert backend._max_hr_pixels(big) == 768 * 1024
    free[0] = 6.4  # Under the margin, but the same canvas still fits.
    assert backend._max_hr_pixels(big) == 768 * 1024
    assert backend._max_hr_pixels(other) < 768 * 1024
    free[0] = 4.7
    assert 640 * 768 <= backend._max_hr_pixels(big) < 768 * 1024
    free[0] = 1.1
    assert backend._max_hr_pixels(big) == 384 * 384


def test_flashvsr_keeps_the_proportions_and_position():
    backend, seen = _fake_flashvsr()
    frame = np.zeros((90, 160, 3), np.uint8)
    frame[:45, :80] = 200
    out = backend.upscale_bgr(frame, scale=4)
    assert seen == [(384, 640)]
    assert out.shape == (360, 640, 3)
    assert out[100, 200].min() > 190 and out[100, 400].max() < 10
    assert out[300, 200].max() < 10
