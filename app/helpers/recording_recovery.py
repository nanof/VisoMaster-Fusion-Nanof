"""Keep an interrupted recording and turn it into a finished video later.

While a recording runs, its temporary video has a small journal next to it with
what is needed to add the sound afterwards. Both are removed when the recording is
saved or discarded, so a journal whose application is gone is a recording that was
cut short.
"""

import json
import os
import subprocess
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import psutil

# One fragment per second of video: the file can be read up to the last fragment even
# if FFmpeg dies. The encoded frames and their times are the same as without it.
FRAGMENTED_MP4_ARGS = [
    "-movflags",
    "+frag_keyframe+delay_moov+default_base_moof",
    "-frag_duration",
    "1000000",
    "-flush_packets",
    "1",
]
JOURNAL_SUFFIX = ".recovery.jsonl"
VERSION = 1


class RecoveryError(RuntimeError):
    """The recording could not be saved; its files are still there."""


def recordings_dir() -> Path:
    return Path(os.getcwd()) / "temp_files" / "default"


def journal_path(video: Path | str) -> Path:
    return Path(video).with_suffix(JOURNAL_SUFFIX)


@dataclass
class InterruptedRecording:
    video: Path
    media_path: Path
    output_path: Path
    start_time_sec: float
    first_frame: int
    fps: float
    created: float
    skipped: set[int] = field(default_factory=set)


class RecordingJournal:
    """Journal of the recording in progress."""

    def __init__(
        self,
        video: Path | str,
        *,
        media_path: str,
        output_path: str,
        start_time_sec: float,
        first_frame: int,
        fps: float,
    ):
        self.path = journal_path(video)
        header = {
            "version": VERSION,
            "pid": os.getpid(),
            "pid_started": psutil.Process().create_time(),
            "created": time.time(),
            "media_path": os.path.abspath(media_path),
            "output_path": os.path.abspath(output_path),
            "start_time_sec": float(start_time_sec),
            "first_frame": int(first_frame),
            "fps": float(fps),
        }
        with self.path.open("w", encoding="utf-8") as stream:
            stream.write(json.dumps(header, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def skip(self, frame_number: int) -> None:
        """Note a frame that is not in the video, so that its sound is left out."""
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"skipped": int(frame_number)}) + "\n")


def _read_journal(video: Path) -> tuple[dict, InterruptedRecording] | None:
    try:
        lines = journal_path(video).read_text(encoding="utf-8").splitlines()
        header = json.loads(lines[0])
        if header["version"] != VERSION:
            return None
        recording = InterruptedRecording(
            video=video,
            media_path=Path(header["media_path"]),
            output_path=Path(header["output_path"]),
            start_time_sec=float(header["start_time_sec"]),
            first_frame=int(header["first_frame"]),
            fps=float(header["fps"]),
            created=float(header["created"]),
        )
        if recording.fps <= 0:
            return None
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None
    for line in lines[1:]:
        try:
            recording.skipped.add(int(json.loads(line)["skipped"]))
        except (ValueError, KeyError, TypeError):
            continue  # The line that was being written when it was cut.
    return header, recording


def is_recoverable(video: Path | str) -> bool:
    return _read_journal(Path(video)) is not None


def _owner_is_running(header: dict) -> bool:
    try:
        started = psutil.Process(int(header["pid"])).create_time()
        return abs(started - float(header["pid_started"])) < 1.0
    except (psutil.Error, ValueError, KeyError, TypeError):
        return False


def find_interrupted(directory: Path | None = None) -> list[InterruptedRecording]:
    """Recordings whose application is gone, oldest first."""
    found = []
    for journal in (directory or recordings_dir()).glob(f"*{JOURNAL_SUFFIX}"):
        video = journal.with_name(journal.name.removesuffix(JOURNAL_SUFFIX) + ".mp4")
        parsed = _read_journal(video)
        if parsed is None or _owner_is_running(parsed[0]):
            continue
        if not video.is_file() or video.stat().st_size == 0:
            remove(video)  # Cut before the first second was written.
            continue
        found.append(parsed[1])
    return sorted(found, key=lambda recording: recording.created)


def remove(video: Path | str) -> None:
    """Delete a temporary video and its journal."""
    for path in (Path(video), journal_path(video)):
        try:
            path.unlink(missing_ok=True)
        except OSError as e:
            print(f"[WARN] Could not remove temporary file {path}: {e}")


def video_duration(path: Path) -> float | None:
    """Seconds of video in *path*, or None if it cannot be read."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        duration = float(result.stdout.strip())
    except ValueError:
        return None
    return duration if result.returncode == 0 and duration > 0 else None


def kept_ranges(
    first_frame: int, frame_count: int, skipped: Iterable[int]
) -> list[tuple[int, int]]:
    """Source ranges, end included, of the *frame_count* frames that were recorded."""
    ranges = []
    start = first_frame
    left = frame_count
    for frame in sorted(f for f in set(skipped) if f >= first_frame):
        length = min(left, frame - start)
        if length > 0:
            ranges.append((start, start + length - 1))
            left -= length
        start = frame + 1
    if left > 0:
        ranges.append((start, start + left - 1))
    return ranges


def _audio_args(recording: InterruptedRecording, duration: float) -> list[str]:
    fps, first = recording.fps, recording.first_frame
    ranges = kept_ranges(first, round(duration * fps), recording.skipped)
    filters = []
    if len(ranges) > 1 or ranges[0][0] != first:
        # Short blocks, so that each cut falls within a millisecond of its frame.
        kept = "+".join(
            f"gte(t,{(a - first) / fps:.6f})*lt(t,{(b + 1 - first) / fps:.6f})"
            for a, b in ranges
        )
        filters = [
            "aresample=async=1:first_pts=0",
            "asetnsamples=n=32:p=0",
            f"aselect='{kept}'",
            "asetpts=N/SR/TB",
        ]
    end = recording.start_time_sec + (ranges[-1][1] + 1 - first) / fps
    return [
        "-ss",
        str(recording.start_time_sec),
        "-to",
        str(end),
        "-i",
        str(recording.media_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-af",
        ",".join([*filters, f"apad=whole_dur={duration:.6f}"]),
        "-shortest",
    ]


def _free_output_path(recording: InterruptedRecording) -> Path:
    base = recording.output_path
    stem = f"{base.stem}_incomplete"
    path = base.with_name(f"{stem}{base.suffix}")
    number = 2
    while path.exists():
        path = base.with_name(f"{stem}_{number}{base.suffix}")
        number += 1
    return path


def save(recording: InterruptedRecording) -> tuple[Path, bool]:
    """Write the finished video. Returns its path and whether the sound was handled.

    The temporary video is only removed once the new one is complete.
    """
    partial = None
    try:
        duration = video_duration(recording.video)
        if duration is None:
            raise RecoveryError("The interrupted video cannot be read.")
        target = _free_output_path(recording)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.stem}.partial{target.suffix}")
        attempts = [(["-map", "0:v:0", "-c:v", "copy", "-an"], False)]
        if recording.media_path.is_file():
            attempts.insert(0, (_audio_args(recording, duration), True))
        error = ""
        for args, with_sound in attempts:
            try:
                result = subprocess.run(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-i",
                        str(recording.video),
                        *args,
                        str(partial),
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
            except OSError as e:
                error = str(e)
                continue
            written = video_duration(partial) if result.returncode == 0 else None
            # The last fragment announces its frames even if they were cut.
            shortest = duration - 1.0 - 2 / recording.fps
            if written is not None and written > shortest:
                os.replace(partial, target)
                remove(recording.video)
                return target, with_sound
            error = result.stderr.strip() or "FFmpeg wrote an incomplete video."
            print(f"[WARN] Recovery: {error}")
        raise RecoveryError(error)
    except OSError as e:
        raise RecoveryError(str(e)) from e
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)
