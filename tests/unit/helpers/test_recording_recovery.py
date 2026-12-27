"""An interrupted recording can be found and saved with its sound."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from app.helpers import recording_recovery as recovery

FPS = 25
needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs FFmpeg"
)


def _ffmpeg(*args) -> bytes:
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)]
    return subprocess.run(command, check=True, capture_output=True).stdout


def _interrupt(video: Path, media: Path, *, first=0, skipped=(), **header) -> None:
    """Journal of a recording whose application is no longer running."""
    journal = recovery.RecordingJournal(
        video,
        media_path=str(media),
        output_path=str(video.parent / "out" / "clip.mp4"),
        start_time_sec=first / FPS,
        first_frame=first,
        fps=FPS,
    )
    for frame in skipped:
        journal.skip(frame)
    lines = journal.path.read_text(encoding="utf-8").splitlines()
    lines[0] = json.dumps({**json.loads(lines[0]), "pid_started": 1.0, **header})
    journal.path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("first", "count", "skipped", "expected"),
    [
        (0, 10, [], [(0, 9)]),
        (100, 10, [3], [(100, 109)]),
        (0, 10, [4, 5, 8], [(0, 3), (6, 7), (9, 12)]),
        (5, 3, [5, 6], [(7, 9)]),
        # The feeder runs ahead of the encoder: later skips were never reached.
        (0, 4, [4, 9], [(0, 3)]),
    ],
)
def test_kept_ranges(first, count, skipped, expected):
    assert recovery.kept_ranges(first, count, skipped) == expected


def test_a_recording_still_in_progress_is_not_offered(tmp_path):
    video = tmp_path / "temp_output_1.mp4"
    video.write_bytes(b"x")
    recovery.RecordingJournal(
        video, media_path="a", output_path="b", start_time_sec=0, first_frame=0, fps=25
    )
    assert recovery.find_interrupted(tmp_path) == []
    assert video.exists() and recovery.is_recoverable(video)


def test_interrupted_recordings_are_found_oldest_first(tmp_path):
    for name, created in (("new", 20.0), ("old", 10.0)):
        video = tmp_path / f"{name}.mp4"
        video.write_bytes(b"x")
        _interrupt(video, tmp_path / "vídeo.mp4", skipped=[7], created=created)
    with recovery.journal_path(tmp_path / "old.mp4").open("a") as stream:
        stream.write('{"skip')  # Cut while it was being written.
    found = recovery.find_interrupted(tmp_path)
    assert [r.video.stem for r in found] == ["old", "new"]
    assert found[0].skipped == {7}
    assert found[0].media_path.name == "vídeo.mp4"


def test_a_recording_without_video_leaves_nothing_behind(tmp_path):
    _interrupt(tmp_path / "missing.mp4", tmp_path / "m.mp4")
    (tmp_path / "empty.mp4").touch()
    _interrupt(tmp_path / "empty.mp4", tmp_path / "m.mp4")
    assert recovery.find_interrupted(tmp_path) == []
    assert list(tmp_path.iterdir()) == []


def test_an_unreadable_journal_does_not_protect_the_video(tmp_path):
    video = tmp_path / "a.mp4"
    video.write_bytes(b"x")
    assert not recovery.is_recoverable(video)
    recovery.journal_path(video).write_text("{", encoding="utf-8")
    assert not recovery.is_recoverable(video)
    assert recovery.find_interrupted(tmp_path) == []


@pytest.fixture
def source(tmp_path):
    """Ten seconds whose sound is a tone of 300 Hz, plus 100 Hz per second."""
    path = tmp_path / "source.mkv"
    _ffmpeg(
        *("-f", "lavfi", "-i", f"testsrc=s=160x90:r={FPS}:d=10"),
        *(
            "-f",
            "lavfi",
            "-i",
            "aevalsrc='sin(2*PI*(300+100*floor(t))*t)':s=48000:d=10",
        ),
        *("-c:v", "mpeg4", "-c:a", "pcm_s16le", path),
    )
    return path


def _record(tmp_path, frames: int) -> Path:
    video = tmp_path / "temp_output_1.mp4"
    _ffmpeg(
        *("-f", "lavfi", "-i", f"testsrc=s=160x90:r={FPS}"),
        *("-frames:v", frames, "-c:v", "mpeg4", "-g", "25"),
        *(*recovery.FRAGMENTED_MP4_ARGS, video),
    )
    return video


def _tones(path: Path) -> list[int]:
    """Tone in the middle of each second."""
    import numpy as np

    raw = _ffmpeg("-i", path, "-ac", "1", "-ar", "48000", "-f", "s16le", "-")
    sound = np.frombuffer(raw, np.int16).astype(float)
    tones = []
    for second in range(len(sound) // 48000):
        part = sound[second * 48000 + 12000 : second * 48000 + 36000]
        tones.append(round(np.abs(np.fft.rfft(part)).argmax() * 2 / 100) * 100)
    return tones


@needs_ffmpeg
def test_the_sound_follows_the_recorded_frames(tmp_path, source):
    video = _record(tmp_path, 100)
    # From second 2, without second 4: seconds 2, 3, 5 and 6.
    _interrupt(video, source, first=50, skipped=range(100, 125))
    path, with_sound = recovery.save(recovery.find_interrupted(tmp_path)[0])
    assert path == tmp_path / "out" / "clip_incomplete.mp4" and with_sound
    assert recovery.video_duration(path) == pytest.approx(4, abs=0.01)
    assert _tones(path) == [500, 600, 800, 900]
    assert not video.exists() and not recovery.journal_path(video).exists()
    assert os.listdir(path.parent) == [path.name]


@needs_ffmpeg
@pytest.mark.parametrize("percent", range(30, 100, 9))
def test_a_video_cut_anywhere_is_saved(tmp_path, source, percent):
    video = _record(tmp_path, 200)
    data = video.read_bytes()
    video.write_bytes(data[: len(data) * percent // 100])
    _interrupt(video, source)
    path, _ = recovery.save(recovery.find_interrupted(tmp_path)[0])
    seconds = recovery.video_duration(path)
    assert 8 * percent / 100 - 1.2 < seconds < 8 * percent / 100 + 1
    assert _tones(path) == [300 + 100 * s for s in range(int(seconds))]


@needs_ffmpeg
def test_without_the_source_the_picture_is_saved(tmp_path):
    _interrupt(_record(tmp_path, 50), tmp_path / "gone.mp4")
    path, with_sound = recovery.save(recovery.find_interrupted(tmp_path)[0])
    assert not with_sound
    assert recovery.video_duration(path) == pytest.approx(2, abs=0.01)


@needs_ffmpeg
def test_a_failed_save_keeps_the_recording_and_other_files(tmp_path, source):
    video = _record(tmp_path, 50)
    _interrupt(video, source)
    (tmp_path / "out").write_text("a file where the folder should be")
    with pytest.raises(recovery.RecoveryError):
        recovery.save(recovery.find_interrupted(tmp_path)[0])
    assert video.exists() and recovery.is_recoverable(video)

    (tmp_path / "out").unlink()
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "clip_incomplete.mp4").write_text("another recording")
    path, _ = recovery.save(recovery.find_interrupted(tmp_path)[0])
    assert path.name == "clip_incomplete_2.mp4"
    assert (path.parent / "clip_incomplete.mp4").read_text() == "another recording"
