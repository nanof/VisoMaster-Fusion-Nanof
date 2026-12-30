"""Recordings keep every video frame even when the source audio ends early."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from app.processors import video_processor as vp_module
from app.processors.video_processor import VideoProcessor

FPS = 30.0

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="ffmpeg is not installed",
)


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def _make_media(path, video_frames, audio_sec):
    _ffmpeg(
        *("-f", "lavfi", "-i", f"testsrc2=s=64x64:r={FPS:g}"),
        *("-f", "lavfi", "-i", "sine=440"),
        *("-map", "0:v", "-map", "1:a", "-frames:v", video_frames),
        *("-c:v", "mpeg4", "-c:a", "aac", "-af", f"atrim=0:{audio_sec}", path),
    )
    return path


def _probe(path, stream, entry):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", stream]
        + ["-show_entries", f"stream={entry}", "-of", "csv=p=0", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(out.stdout.strip().strip(","))


@needs_ffmpeg
@pytest.mark.parametrize("audio_sec", [0.5, 1.9, 2.0, 5.0])
def test_mux_keeps_every_frame_and_matches_the_audio_length(tmp_path, audio_sec):
    video = _make_media(tmp_path / "video.mp4", 60, 2.0)
    source = _make_media(tmp_path / "source.mp4", 60, audio_sec)
    out = tmp_path / "out.mp4"

    _ffmpeg(
        *("-i", video, "-i", source, "-map", "0:v:0", "-map", "1:a:0?"),
        *("-c:v", "copy", "-c:a", "aac"),
        *VideoProcessor._pad_audio_to_video_args(60 / FPS),
        out,
    )

    assert _probe(out, "v", "nb_read_frames") == 60
    assert _probe(out, "a", "duration") == pytest.approx(2.0, abs=0.05)


def _segment_processor(tmp_path):
    media = tmp_path / "input.mp4"
    media.write_bytes(b"media")
    return SimpleNamespace(
        main_window=SimpleNamespace(
            control=defaultdict(
                lambda: "0",
                FrameEnhancerEnableToggle=False,
                FrameEnhancerDownToggle=False,
                HDREncodeToggle=False,
            )
        ),
        file_type="video",
        media_path=str(media),
        fps=FPS,
        current_frame=np.zeros((64, 64, 3), dtype=np.uint8),
        is_processing_segments=True,
        current_segment_index=0,
        segments_to_process=[(30, 89)],
        _get_adaptive_recording_quality=lambda *a, **k: 18,
    )


def test_segment_requests_the_audio_of_its_last_frame(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(
        vp_module.subprocess, "Popen", lambda args, **k: commands.append(args)
    )
    vp = _segment_processor(tmp_path)

    assert VideoProcessor.create_ffmpeg_subprocess(vp, str(tmp_path / "segment.mp4"))

    args = commands[0]
    assert float(args[args.index("-ss") + 1]) == pytest.approx(1.0)
    assert float(args[args.index("-to") + 1]) == pytest.approx(3.0)
    assert args[args.index("-af") + 1] == "apad=whole_dur=2.000000"
    assert args.count("-af") == 1


@needs_ffmpeg
def test_segment_audio_rebuild_keeps_every_frame(tmp_path):
    segment = _make_media(tmp_path / "segment_000.mp4", 58, 2.0)
    rebuilt = tmp_path / "rebuilt.m4a"
    _ffmpeg("-f", "lavfi", "-i", "sine=440:d=1", "-c:a", "aac", rebuilt)
    vp = SimpleNamespace(
        total_skipped_frames=2,
        manual_dropped_skip_count=2,
        read_error_skip_count=0,
        temp_segment_files=[str(segment)],
        segment_temp_dir=str(tmp_path),
        current_segment_index=0,
        segments_to_process=[(0, 59)],
        last_displayed_frame=59,
        frames_written=58,
        fps=FPS,
        _identify_frame_segments=lambda end: [(0, 9), (12, end)],
        _extract_audio_segments=lambda *a, **k: (True, ["a.m4a"]),
        _concatenate_audio_segments=lambda *a, **k: str(rebuilt),
    )

    VideoProcessor._rebuild_segment_audio_if_needed(vp, 1)

    assert _probe(segment, "v", "nb_read_frames") == 58
    assert _probe(segment, "a", "duration") == pytest.approx(58 / FPS, abs=0.05)


@needs_ffmpeg
def test_skipped_frame_after_the_audio_end_keeps_the_audio(tmp_path):
    source = _make_media(tmp_path / "source.mp4", 60, 1.0)
    vp = SimpleNamespace(fps=FPS, recording_source_fps=FPS, media_path=str(source))
    vp._validate_audio_file = lambda path: VideoProcessor._validate_audio_file(vp, path)

    # Frame 45 was skipped and the audio ends at frame 30.
    ok, files = VideoProcessor._extract_audio_segments(
        vp, [(0, 44), (46, 59)], str(tmp_path)
    )

    assert ok
    assert [_probe(path, "a", "duration") for path in files] == [
        pytest.approx(45 / FPS, abs=0.05),
        pytest.approx(14 / FPS, abs=0.05),
    ]


@needs_ffmpeg
@pytest.mark.parametrize("resize", [False, True])
def test_hdr_recording_keeps_the_colours_and_is_marked_as_hdr(tmp_path, resize):
    vp = _segment_processor(tmp_path)
    vp.main_window.control.update(
        HDREncodeToggle=True,
        FFPresetsHDRSelection="ultrafast",
        FrameEnhancerDownToggle=resize,
    )
    _make_media(tmp_path / "input.mp4", 90, 3.0)
    colours = [(30, 40, 200), (40, 190, 50), (210, 60, 30), (128, 128, 128)]
    frame = np.zeros((128, 128, 3), np.uint8)
    for i, bgr in enumerate(colours):
        frame[:, i * 32 : (i + 1) * 32] = bgr
    vp.current_frame = frame
    out = tmp_path / "segment.mp4"

    assert VideoProcessor.create_ffmpeg_subprocess(vp, str(out))
    vp.recording_sp.communicate(frame.tobytes() * 60)

    assert vp.recording_sp.returncode == 0
    info = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries"]
        + ["stream=pix_fmt,color_space,color_transfer,color_primaries"]
        + ["-of", "default=nk=1:nw=1", str(out)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert info == ["yuv420p10le", "bt2020nc", "smpte2084", "bt2020"]
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(out), "-frames:v", "1"]
        + ["-vf", "scale=in_color_matrix=bt2020:in_range=tv:out_range=pc"]
        + ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        check=True,
        capture_output=True,
    ).stdout
    height, width = _probe(out, "v", "height"), _probe(out, "v", "width")
    decoded = np.frombuffer(raw, np.uint8).reshape(int(height), int(width), 3)
    step = decoded.shape[1] // 4
    for i, bgr in enumerate(colours):
        shown = decoded[decoded.shape[0] // 2, i * step + step // 2]
        assert np.abs(shown.astype(int) - bgr).max() <= 6


def _has_hevc_nvenc():
    if not shutil.which("ffmpeg"):
        return False
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=256x256:d=0.1"]
    command += ["-c:v", "hevc_nvenc", "-f", "null", "-"]
    return subprocess.run(command, capture_output=True).returncode == 0


@needs_ffmpeg
@pytest.mark.parametrize("resize", [False, True])
def test_sdr_recording_keeps_the_colours_in_hd_players(tmp_path, resize):
    if not _has_hevc_nvenc():
        pytest.skip("needs an NVIDIA encoder")
    vp = _segment_processor(tmp_path)
    vp.main_window.control.update(
        FFPresetsSDRSelection="p5", FrameEnhancerDownToggle=resize
    )
    _make_media(tmp_path / "input.mp4", 90, 3.0)
    colours = [(40, 40, 200), (50, 190, 40), (210, 60, 30), (128, 128, 128)]
    frame = np.zeros((256, 256, 3), np.uint8)
    for i, bgr in enumerate(colours):
        frame[:, i * 64 : (i + 1) * 64] = bgr
    vp.current_frame = frame
    out = tmp_path / "segment.mp4"

    assert VideoProcessor.create_ffmpeg_subprocess(vp, str(out))
    vp.recording_sp.communicate(frame.tobytes() * 60)

    assert vp.recording_sp.returncode == 0
    info = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries"]
        + ["stream=width,height,color_range,color_space,color_transfer,color_primaries"]
        + ["-of", "json", str(out)],
        check=True,
        capture_output=True,
    ).stdout
    stream = json.loads(info)["streams"][0]
    assert stream["color_range"] == "tv"
    for tag in ("color_space", "color_transfer", "color_primaries"):
        assert stream[tag] == "bt709"
    # Read as BT.709 whatever the tag says, like the players do with HD videos.
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(out), "-frames:v", "1"]
        + ["-vf", "setparams=colorspace=bt709,scale=in_range=tv:out_range=pc"]
        + ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        check=True,
        capture_output=True,
    ).stdout
    height, width = stream["height"], stream["width"]
    picture = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
    for i, bgr in enumerate(colours):
        x = (2 * i + 1) * width // 8
        assert np.abs(picture[height // 2, x].astype(int) - bgr).max() <= 5
