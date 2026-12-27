"""NVIDIA frame generation: package wrapper, preview order and recording pass."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from app.helpers import nvidia_framegen as nf
from app.processors import video_processor as vpm
from app.processors.video_processor import VideoProcessor


def _frame(value: int) -> np.ndarray:
    return np.full((4, 6, 3), value, np.uint8)


def _preview_vp(**control) -> SimpleNamespace:
    vp = SimpleNamespace(
        main_window=SimpleNamespace(
            control={
                "PreviewFrameGenEnableToggle": True,
                "FrameInterpolationMethodSelection": nf.NVIDIA_FRAMEGEN_METHOD,
                "PreviewInterpolationStepsPerFrameSelection": "2",
                "LiveSoundDelayDecimalSlider": 0.30,
                **control,
            }
        ),
        file_type="video",
        recording=False,
        is_processing_segments=False,
        fps=30.0,
        target_delay_sec=1 / 30,
        _smooth_decouple_substep=0,
        _neural_decouple_curr=None,
        _neural_decouple_ema_dt=1 / 30,
        _neural_decouple_last_arrival_t=None,
        _neural_rife_gen_counter=0,
        _nvidia_framegen_warned=False,
    )
    for name in (
        "_reset_neural_decouple_buffers",
        "_neural_decouple_on_metronome_frame",
        "_neural_decouple_composite_frame",
        "_nvidia_decouple_frame",
        "_on_neural_rife_async_done",
        "_audio_start_delay_ms",
        "_preview_frame_gen_wanted",
        "_preview_neural_decouple_display_active",
        "_preview_frame_interpolation_is_neural",
        "_preview_frame_interpolation_is_nvidia",
        "_smooth_decouple_steps_per_frame_effective",
        "_preview_steps_per_frame_base",
    ):
        setattr(vp, name, getattr(VideoProcessor, name).__get__(vp))
    vp._reset_neural_decouple_buffers()
    return vp


@pytest.fixture
def jobs(monkeypatch):
    started: list = []
    pool = SimpleNamespace(start=started.append)
    monkeypatch.setattr(
        vpm, "QThreadPool", SimpleNamespace(globalInstance=lambda: pool)
    )
    return started


def _finish(vp, job) -> None:
    mid = (int(job._prev[0, 0, 0]) + int(job._curr[0, 0, 0])) // 2
    vp._on_neural_rife_async_done([_frame(mid)], job._generation, None)


def _shown(vp) -> int:
    return int(vp._neural_decouple_composite_frame()[0, 0, 0])


def test_preview_shows_frames_in_order_when_generation_takes_a_whole_frame(jobs):
    vp = _preview_vp()
    shown = []
    for n in range(6):
        if n >= 2:
            _finish(vp, jobs[n - 2])  # the pair started one frame ago
        vp._neural_decouple_on_metronome_frame(_frame(n * 10), n, None)
        for vp._smooth_decouple_substep in (0, 1):
            shown.append(_shown(vp))
    assert shown[4:] == [0, 5, 10, 15, 20, 25, 30, 35]
    assert len(vp._nvidia_decouple_mids) <= 2


def test_preview_repeats_the_source_frame_when_generation_is_late(jobs):
    vp = _preview_vp()
    for n in range(4):
        vp._neural_decouple_on_metronome_frame(_frame(n * 10), n, None)
    vp._smooth_decouple_substep = 1
    assert _shown(vp) == 10


def test_results_of_a_previous_playback_are_ignored(jobs):
    vp = _preview_vp()
    for n in range(3):
        vp._neural_decouple_on_metronome_frame(_frame(n), n, None)
    vp._reset_neural_decouple_buffers()
    for n in range(3):
        vp._neural_decouple_on_metronome_frame(_frame(100 + n), n, None)
    _finish(vp, jobs[0])
    _finish(vp, jobs[1])
    assert vp._nvidia_decouple_mids == {}


def test_live_sound_wait_makes_up_for_the_preview_delay():
    assert _preview_vp()._audio_start_delay_ms() == 233
    assert _preview_vp(LiveSoundDelayDecimalSlider=0.01)._audio_start_delay_ms() == 0
    assert _preview_vp(PreviewFrameGenEnableToggle=False)._audio_start_delay_ms() == 300
    linear = _preview_vp(FrameInterpolationMethodSelection="Linear (GPU)")
    assert linear._audio_start_delay_ms() == 300


def test_generator_rejects_mismatched_frames():
    with pytest.raises(ValueError):
        nf.NvidiaFrameGenerator().interpolate(
            _frame(0), np.zeros((2, 2, 3), np.uint8), 0.5
        )


def test_missing_package_keeps_the_original_recording(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "nvvfx", None)
    video = tmp_path / "rec.mp4"
    video.write_bytes(b"original")
    done: list = []
    vp = SimpleNamespace(
        main_window=SimpleNamespace(
            control={},
            models_processor=SimpleNamespace(
                frame_enhancers=SimpleNamespace(
                    make_nvidia_framegen=lambda high_quality: nf.NvidiaFrameGenerator(
                        high_quality
                    )
                )
            ),
        ),
        _probe_source_video_metrics=lambda _p: {"width": 64.0, "height": 48.0},
        _video_file_has_audio_stream=lambda _p: False,
        _probe_video_duration=lambda _p: 1.0,
        _rife_framegen_encoder_args=lambda *_: [],
        post_record_framegen_done=SimpleNamespace(emit=lambda *a: done.append(a)),
    )

    class SyncThread:
        def __init__(self, target, **_kw):
            self.start = target

    monkeypatch.setattr(vpm.threading, "Thread", SyncThread)
    VideoProcessor._start_rife_post_record_framegen(
        vp, str(video), 30.0, 2, engine="NVIDIA"
    )
    assert video.read_bytes() == b"original"
    assert done and done[0][0] is False
    assert list(tmp_path.iterdir()) == [video]
