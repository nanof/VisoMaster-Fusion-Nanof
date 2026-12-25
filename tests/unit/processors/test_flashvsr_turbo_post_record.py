"""FlashVSR+ Turbo: a pass over the finished recording, chained with frame gen."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

import app.processors.pytorch_extras.pipeline_upscaler.flashvsr_turbo as ft
from app.processors.pytorch_extras.pipeline_upscaler.engine import (
    PipelineUpscalerEngine,
)
from app.processors.pytorch_extras.pipeline_upscaler.scale import (
    PIPELINE_UPSCALER_TYPE_FLASHVSR_TURBO,
    pipeline_upscaler_output_dims,
)
from app.processors.video_processor import VideoProcessor
from app.processors.workers.frame_worker import FrameWorker

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
TURBO = {
    "PipelineUpscalerEnableToggle": True,
    "PipelineUpscalerTypeSelection": PIPELINE_UPSCALER_TYPE_FLASHVSR_TURBO,
    "PipelineUpscalerScaleSelection": "2x",
}


def test_recording_keeps_its_size_until_the_pass():
    dims = pipeline_upscaler_output_dims(TURBO, frame_height=270, frame_width=480)
    assert dims == (270, 480)


def test_frame_worker_leaves_frames_alone_without_warning(capsys):
    frame = np.zeros((4, 4, 3), np.uint8)
    worker = SimpleNamespace(models_processor=SimpleNamespace(), frame_number=0)
    assert FrameWorker._pipeline_upscaler_apply_bgr(worker, frame, TURBO) is frame
    assert capsys.readouterr().out == ""


def test_engine_only_checks_the_files(monkeypatch):
    base = "app.processors.pytorch_extras.pipeline_upscaler."
    asked = []
    monkeypatch.setattr(base + "engine.missing_python_deps", lambda _t: [])
    monkeypatch.setattr(base + "engine.assets_ready", lambda _t: True)
    monkeypatch.setattr(base + "download.ensure_weights", asked.append)
    engine = PipelineUpscalerEngine()
    assert engine.load(PIPELINE_UPSCALER_TYPE_FLASHVSR_TURBO) is True
    assert asked == [PIPELINE_UPSCALER_TYPE_FLASHVSR_TURBO]
    assert not engine.is_loaded


def test_working_size_adapts_to_free_vram():
    assert ft.working_size(1080, 1920, 14.0) == (1080, 1920)
    h, w = ft.working_size(1080, 1920, 8.0)
    assert h < 1080 and abs(w / h - 16 / 9) < 0.01
    assert ft._fits(h, w, 8.0, offload=True)
    assert ft.working_size(1080, 1920, 3.0) is None
    # A small output is not refused for being small.
    assert ft.working_size(120, 160, 14.0) == (120, 160)


def test_blocks_release_the_gpu_lock_while_reading():
    turbo = ft.FlashVSRTurbo()
    turbo._to_canvas = lambda batch, _size: len(batch)
    held = []

    def frames():
        for i in range(40):
            held.append(turbo._gpu_lock.locked())
            yield i

    turbo._gpu_lock.acquire()
    assert list(turbo._blocks(frames(), (8, 8))) == [17, 16, 7]
    assert turbo._gpu_lock.locked()
    assert not any(held)


def _run_and_wait(vp, video):
    vp._run_post_record_passes(str(video))
    for thread in threading.enumerate():
        if thread.name == "FlashVSRTurboPostRecord":
            thread.join(30)


class _FakeTurbo:
    size = (96, 128)
    fail = False
    unloaded = 0

    def __init__(self, gpu_lock=None):
        pass

    def ensure_ready(self):
        pass

    def free_vram_gib(self):
        return 14.0

    def load(self, size, color_fix=True):
        pass

    def unload(self):
        type(self).unloaded += 1

    def upscale(self, frames, size, write):
        for i, frame in enumerate(frames):
            if self.fail and i == 3:
                raise RuntimeError("CUDA out of memory")
            write(np.resize(frame, (*size, 3)))


@pytest.fixture
def vp(monkeypatch):
    monkeypatch.setattr(
        "app.processors.video_processor.common_widget_actions."
        "create_and_show_toast_message",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(ft, "FlashVSRTurbo", _FakeTurbo)
    monkeypatch.setattr(_FakeTurbo, "fail", False)
    monkeypatch.setattr(_FakeTurbo, "unloaded", 0)
    v = SimpleNamespace(
        main_window=SimpleNamespace(
            control=dict(TURBO),
            models_processor=SimpleNamespace(cuda_graph_capture_lock=threading.Lock()),
        ),
        framegen=[],
        results=[],
    )
    for name in (
        "_run_post_record_passes",
        "_start_post_record_upscale",
        "_on_post_record_upscale_done",
        "_probe_video_stream_fps",
        "_probe_source_video_metrics",
        "_parse_ffprobe_frame_rate_fraction",
        "_parse_ffprobe_fps",
        "_video_file_has_audio_stream",
        "_probe_video_duration",
    ):
        member = VideoProcessor.__dict__[name]
        if isinstance(member, staticmethod):
            setattr(v, name, member.__func__)
        else:
            setattr(v, name, MethodType(member, v))
    v._rife_framegen_encoder_args = lambda *_: [
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
    ]  # fmt: skip
    v._apply_post_record_minterpolate_if_enabled = lambda *a: v.framegen.append(a)

    def emit(*args):
        v.results.append(args)
        v._on_post_record_upscale_done(*args)

    v.post_record_upscale_done = SimpleNamespace(emit=emit)
    return v


def _clip(path):
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=64x48:rate=10:duration=2",
            "-f", "lavfi", "-i", "sine=duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path),
        ],
        check=True,
    )  # fmt: skip


def _probe(path):
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-show_entries",
            "stream=codec_type,width,height,nb_read_frames,r_frame_rate",
            "-of", "json", str(path),
        ],
        check=True, capture_output=True, text=True,
    ).stdout  # fmt: skip
    return {s["codec_type"]: s for s in json.loads(out)["streams"]}


@needs_ffmpeg
def test_upscales_in_place_then_generates_frames(vp, tmp_path):
    video = tmp_path / "rec.mp4"
    _clip(video)
    _run_and_wait(vp, video)

    streams = _probe(video)
    v = streams["video"]
    assert (v["width"], v["height"]) == (128, 96)
    assert (v["nb_read_frames"], v["r_frame_rate"]) == ("20", "10/1")
    assert "audio" in streams
    assert vp.results[0][0] is True
    assert vp.framegen == [(str(video), TURBO)]
    assert _FakeTurbo.unloaded == 1
    assert list(tmp_path.iterdir()) == [video]


@needs_ffmpeg
def test_failure_keeps_the_original_and_still_generates_frames(
    vp, tmp_path, monkeypatch
):
    monkeypatch.setattr(_FakeTurbo, "fail", True)
    video = tmp_path / "rec.mp4"
    _clip(video)
    original = video.read_bytes()
    _run_and_wait(vp, video)

    assert video.read_bytes() == original
    assert vp.results[0][0] is False
    assert len(vp.framegen) == 1
    assert _FakeTurbo.unloaded == 1
    assert list(tmp_path.iterdir()) == [video]


@needs_ffmpeg
def test_keeps_the_result_when_the_original_is_in_use(vp, tmp_path, monkeypatch):
    video = tmp_path / "rec.mp4"
    _clip(video)

    def replace(_src, _dst):
        raise PermissionError("in use")

    monkeypatch.setattr("app.processors.video_processor.os.replace", replace)
    _run_and_wait(vp, video)

    ok, _msg, path, _ctrl = vp.results[0]
    assert ok and path != str(video)
    assert _probe(path)["video"]["width"] == 128
    assert vp.framegen[0][0] == path


def test_error_before_the_pass_does_not_reach_the_caller(vp, tmp_path):
    def boom(*_a):
        raise RuntimeError("boom")

    vp._start_post_record_upscale = boom
    vp._run_post_record_passes(str(tmp_path / "rec.mp4"))
    assert len(vp.framegen) == 1


@pytest.mark.parametrize(
    "change", [{"PipelineUpscalerEnableToggle": False}, {"HDREncodeToggle": True}]
)
def test_not_applicable_goes_straight_to_frame_generation(vp, tmp_path, change):
    video = tmp_path / "rec.mp4"
    video.write_bytes(b"original")
    vp.main_window.control.update(change)
    _run_and_wait(vp, video)
    assert vp.results == [] and len(vp.framegen) == 1
    assert video.read_bytes() == b"original"
