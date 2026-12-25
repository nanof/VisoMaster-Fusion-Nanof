"""Upscaling of small sources: when it applies and what happens if it cannot."""

from __future__ import annotations

import io
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from app.helpers import miscellaneous as misc_helpers
from app.helpers.nvidia_upscale import NvidiaUpscaler
from app.processors.video_processor import VideoProcessor


class _Capture:
    def __init__(self, height: int, width: int) -> None:
        self._frame = np.zeros((height, width, 3), np.uint8)

    def read(self):
        return True, self._frame.copy()


def _recorder(calls: list):
    def upscale(frame, width, height):
        calls.append((frame.shape[:2], width, height))
        return np.full((height, width, 3), 7, np.uint8)

    return upscale


@pytest.mark.parametrize(
    "rotation, target, expected",
    [
        (0, 720, [((480, 854), 1282, 720)]),
        (90, 1080, [((854, 480), 608, 1080)]),
        (0, 480, []),
        (0, 240, []),
        (0, None, []),
    ],
)
def test_read_frame_uses_the_upscaler_only_for_small_sources(
    rotation, target, expected
):
    calls: list = []
    capture = _Capture(480, 854)
    ret, frame = misc_helpers.read_frame(
        capture, rotation, target, upscaler=_recorder(calls)
    )
    _, default = misc_helpers.read_frame(capture, rotation, target)
    assert ret and calls == expected
    assert frame.shape == default.shape


@pytest.mark.parametrize("target", [240, 1080])
def test_gpu_capture_is_not_rotated_twice(monkeypatch, target):
    torch = pytest.importorskip("torch")

    class GpuCapture:
        def read_gpu(self, rotation, target_height):
            assert rotation == 90 and target_height is None
            return True, torch.zeros((3, 854, 480), dtype=torch.uint8)

    monkeypatch.setattr(misc_helpers, "is_gpu_backed_capture", lambda _c: True)
    calls: list = []
    _, frame = misc_helpers.read_frame(
        GpuCapture(), 90, target, upscaler=_recorder(calls)
    )
    assert frame.shape[0] == target and frame.shape[1] < target
    assert len(calls) == (1 if target > 854 else 0)


def _vp(upscaler, *, recording=False, enabled=True) -> VideoProcessor:
    vp = VideoProcessor.__new__(VideoProcessor)
    vp.__dict__.update(
        main_window=SimpleNamespace(
            control={
                "GlobalInputResizeToggle": True,
                "GlobalInputResizeNvidiaToggle": enabled,
            },
            models_processor=SimpleNamespace(
                frame_enhancers=SimpleNamespace(
                    get_nvidia_input_upscaler=lambda _ready: upscaler
                )
            ),
        ),
        recording=recording,
        is_processing_segments=False,
        input_upscaler_ready=SimpleNamespace(emit=lambda: None),
        _input_upscale_warned=False,
        media_rotation=0,
    )
    return vp


class _FakeUpscaler:
    def __init__(self, ready=False, fails=False):
        self.ready, self.fails, self.loads = ready, fails, 0

    def load_in_background(self):
        self.loads += 1

    def upscale(self, _frame, width, height):
        if self.fails:
            raise RuntimeError("no GPU")
        return np.full((height, width, 3), 7, np.uint8)


def test_preview_does_not_wait_for_the_model_but_recording_does():
    frame = np.zeros((4, 6, 3), np.uint8)
    loading = _FakeUpscaler()
    assert _vp(loading)._upscale_input_frame(frame, 12, 8).max() == 0
    assert loading.loads == 1
    assert _vp(loading, recording=True)._upscale_input_frame(frame, 12, 8).min() == 7
    ready = _FakeUpscaler(ready=True)
    assert _vp(ready)._upscale_input_frame(frame, 12, 8).min() == 7


def test_failure_falls_back_to_the_same_size_and_warns_once(capsys):
    vp = _vp(_FakeUpscaler(ready=True, fails=True))
    for _ in range(3):
        out = vp._upscale_input_frame(np.zeros((4, 6, 3), np.uint8), 12, 8)
        assert out.shape == (8, 12, 3)
    assert capsys.readouterr().out.count("[WARN]") == 1


def test_upscaler_needs_both_toggles():
    assert _vp(None)._input_upscaler() is not None
    assert _vp(None, enabled=False)._input_upscaler() is None
    vp = _vp(None)
    vp.main_window.control["GlobalInputResizeToggle"] = False
    assert vp._input_upscaler() is None


@pytest.mark.parametrize("enabled", [True, False])
def test_ffmpeg_stream_sends_native_frames_when_python_upscales(monkeypatch, enabled):
    vp = _vp(_FakeUpscaler(ready=True), enabled=enabled)
    vp.__dict__.update(
        media_path="v.mp4",
        ffmpeg_input_sp=None,
        ffmpeg_input_prefetched_frame=None,
        _preview_fps_cap_active=True,
        _capture_source_size=lambda: (64, 48),
        _stop_recording_ffmpeg_input_stream=lambda: None,
    )
    size = (64, 48) if enabled else (96, 72)
    started: list = []

    def popen(args, **_kw):
        started.append(" ".join(args))
        return SimpleNamespace(stdout=io.BytesIO(bytes(size[0] * size[1] * 3)))

    monkeypatch.setattr("app.processors.video_processor.subprocess.Popen", popen)
    assert vp._start_recording_ffmpeg_input_stream(0, 30.0, 72)
    assert ("scale=" in started[0]) is not enabled
    ret, frame = vp._read_frame_from_ffmpeg_input_stream()
    assert ret and frame.shape == (72, 96, 3)
    assert frame.max() == (7 if enabled else 0)


def test_missing_package_is_reported_once_and_never_ready(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "nvvfx", None)
    ready: list = []
    upscaler = NvidiaUpscaler(on_ready=lambda: ready.append(1))
    upscaler._background_load()
    for _ in range(2):
        with pytest.raises(ImportError):
            upscaler.upscale(np.zeros((4, 6, 3), np.uint8), 12, 8)
    assert not upscaler.ready and not ready
    assert capsys.readouterr().out.count("[WARN]") == 1


def test_closed_upscaler_does_not_load_again():
    upscaler = NvidiaUpscaler()
    upscaler.close()
    upscaler.load_in_background()
    assert not upscaler._loading
    with pytest.raises(RuntimeError):
        upscaler.upscale(np.zeros((4, 6, 3), np.uint8), 12, 8)
