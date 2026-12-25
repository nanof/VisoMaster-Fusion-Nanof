"""Post-record RIFE frame generation: frame schedule, cuts and the FFmpeg pass."""

from __future__ import annotations

import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from app.helpers import rife_framegen as rf


def _frame(value: int, h: int = 8, w: int = 8) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


def test_capped_multiplier_keeps_integer_ratio_under_120fps():
    assert rf.capped_multiplier(2, 30.0) == 2
    assert rf.capped_multiplier(4, 30.0) == 4
    assert rf.capped_multiplier(4, 50.0) == 2  # 150 fps would exceed the cap
    assert rf.capped_multiplier(3, 60.0) == 2
    assert rf.capped_multiplier(2, 90.0) == 0  # no multiple of 2 fits
    assert rf.capped_multiplier(2, 0.0) == 0


def test_interpolation_timesteps():
    assert rf.interpolation_timesteps(2) == [0.5]
    assert rf.interpolation_timesteps(4) == [0.25, 0.5, 0.75]


def test_generate_frames_interpolates_within_a_shot_and_pads_the_end():
    calls = []

    def interp(a, b, t):
        calls.append((int(a[0, 0, 0]), int(b[0, 0, 0]), t))
        return _frame(int(a[0, 0, 0] * (1 - t) + b[0, 0, 0] * t))

    out = list(rf.generate_frames([_frame(0), _frame(20), _frame(40)], 2, interp))

    assert [int(f[0, 0, 0]) for f in out] == [0, 10, 20, 30, 40, 40]
    assert calls == [(0, 20, 0.5), (20, 40, 0.5)]


def test_generate_frames_repeats_instead_of_blending_across_a_cut():
    def interp(a, b, t):
        raise AssertionError("must not interpolate across a scene cut")

    out = list(rf.generate_frames([_frame(0), _frame(200)], 3, interp))

    assert [int(f[0, 0, 0]) for f in out] == [0, 0, 0, 200, 200, 200]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_run_rife_framegen_doubles_the_frame_count(tmp_path):
    src = tmp_path / "in.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=64x48:rate=10:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src),
        ],
        check=True,
    )  # fmt: skip
    dst = tmp_path / "out.mp4"
    seen = []

    def interp(a, b, t):
        seen.append(t)
        return a

    written = rf.run_rife_framegen(
        str(src),
        str(dst),
        width=64,
        height=48,
        fps_in=10.0,
        mult=2,
        interpolate=interp,
        video_encoder_args=["-c:v", "libx264", "-pix_fmt", "yuv420p"],
        has_audio=False,
    )

    assert written == 20
    assert seen and set(seen) == {0.5}
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames,r_frame_rate", "-of", "csv=p=0",
            str(dst),
        ],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    rate, frames = probe.stdout.strip().split(",")
    assert int(frames) == 20
    assert rate == "20/1"


def _make_clip(path, frames=10):
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc=size=64x48:rate=10:duration={frames / 10}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
    )  # fmt: skip


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_video_that_starts_late_keeps_its_frame_count(tmp_path):
    clip, late = tmp_path / "clip.mp4", tmp_path / "late.mp4"
    _make_clip(clip)
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-itsoffset", "0.08",
            "-i", str(clip), "-f", "lavfi", "-i", "sine=duration=1",
            "-c:v", "copy", "-c:a", "aac", str(late),
        ],
        check=True,
    )  # fmt: skip

    def copy(frames, write):
        for frame in frames:
            write(frame)

    written = rf.stream_through_ffmpeg(
        str(late),
        str(tmp_path / "out.mp4"),
        width=64,
        height=48,
        out_width=64,
        out_height=48,
        fps_in=10.0,
        fps_out=10.0,
        process=copy,
        video_encoder_args=["-c:v", "libx264", "-pix_fmt", "yuv420p"],
        has_audio=True,
    )
    assert written == 10


def _fake_vp(video_size, models, done):

    vp = SimpleNamespace(
        main_window=SimpleNamespace(
            control={"FFQualitySlider": 20}, models_processor=models
        ),
        _probe_source_video_metrics=lambda _p: {
            "width": float(video_size[0]),
            "height": float(video_size[1]),
        },
        _video_file_has_audio_stream=lambda _p: False,
        _probe_video_duration=lambda _p: 1.0,
        post_record_framegen_done=SimpleNamespace(emit=lambda *a: done.append(a)),
    )
    vp._rife_framegen_encoder_args = lambda *_: ["-c:v", "libx264"]
    return vp


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_rife_failure_mid_export_keeps_the_original_video(tmp_path, monkeypatch):
    from app.processors.video_processor import VideoProcessor

    video = tmp_path / "rec.mp4"
    _make_clip(video)
    original = video.read_bytes()
    calls = []

    def interp(a, b, t, model_key=None, strict=False):
        calls.append(strict)
        if len(calls) == 3:
            raise RuntimeError("CUDA out of memory")
        return a

    models = SimpleNamespace(
        get_onnx_session=lambda _k: object(),
        load_model=lambda _k: object(),
        frame_enhancers=SimpleNamespace(run_rife_preview_interpolate=interp),
    )
    done = []
    vp = _fake_vp((64, 48), models, done)
    monkeypatch.setattr("app.processors.video_processor.threading.Thread", _SyncThread)

    VideoProcessor._start_rife_post_record_framegen(vp, str(video), 10.0, 2)

    assert calls == [True, True, True]  # export asks for errors, not blends
    assert video.read_bytes() == original
    assert done and done[0][0] is False
    assert list(tmp_path.iterdir()) == [video]


class _SyncThread:
    def __init__(self, target, **_kw):
        self._target = target

    def start(self):
        self._target()


def test_missing_rife_model_keeps_the_original_video(tmp_path, monkeypatch):
    from app.processors.video_processor import VideoProcessor

    video = tmp_path / "rec.mp4"
    video.write_bytes(b"original")
    done = []
    models = SimpleNamespace(
        get_onnx_session=lambda _k: None,
        load_model=lambda _k: None,
        frame_enhancers=SimpleNamespace(),
    )
    vp = _fake_vp((64, 48), models, done)
    # The real encoder arguments, built from the control dict.
    vp._rife_framegen_encoder_args = lambda *_: (
        VideoProcessor._rife_framegen_encoder_args(vp)
    )

    monkeypatch.setattr("app.processors.video_processor.threading.Thread", _SyncThread)

    VideoProcessor._start_rife_post_record_framegen(vp, str(video), 30.0, 2)

    assert video.read_bytes() == b"original"
    assert done and done[0][0] is False
    assert list(tmp_path.iterdir()) == [video]
