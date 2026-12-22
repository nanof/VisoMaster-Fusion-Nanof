"""Post-record frame generation with RIFE: stream a finished video through a
neural interpolator and re-encode it at an integer multiple of its frame rate.

Frames are decoded and encoded through FFmpeg pipes, one pair at a time, so the
whole video is never held in memory. The interpolator is injected, which keeps
this module free of model and Qt dependencies.
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import threading
from typing import Callable, Optional, Sequence

import numpy as np

# Mean absolute difference (0-255) above which two frames are treated as a cut:
# interpolating across a cut only produces a ghosted cross-fade.
SCENE_CUT_MAD = 42.0
MAX_OUTPUT_FPS = 120.0

InterpolateFn = Callable[[np.ndarray, np.ndarray, float], np.ndarray]

# One pass at a time: each holds several GB of VRAM. A second recording that
# finishes meanwhile waits for the first pass instead of running beside it.
EXPORT_LOCK = threading.Lock()


def capped_multiplier(mult: int, fps_in: float, max_fps: float = MAX_OUTPUT_FPS) -> int:
    """Largest integer multiplier <= ``mult`` that keeps the output under ``max_fps``.

    Returns 0 when no multiplier of at least 2 fits.
    """
    if fps_in <= 0:
        return 0
    allowed = int(math.floor(max_fps / fps_in + 1e-6))
    m = min(int(mult), allowed)
    return m if m >= 2 else 0


def interpolation_timesteps(mult: int) -> list[float]:
    """Timesteps of the synthetic frames between two source frames."""
    return [k / float(mult) for k in range(1, int(mult))]


def is_scene_cut(
    a: np.ndarray, b: np.ndarray, threshold: float = SCENE_CUT_MAD
) -> bool:
    # Subsample: the decision needs the global level, not every pixel.
    sa = a[::4, ::4].astype(np.int16)
    sb = b[::4, ::4].astype(np.int16)
    return float(np.mean(np.abs(sa - sb))) > threshold


def generate_frames(
    frames,
    mult: int,
    interpolate: InterpolateFn,
    scene_cut_threshold: float = SCENE_CUT_MAD,
):
    """Yield the output sequence for an iterable of BGR frames.

    Every source frame is followed by ``mult - 1`` frames: RIFE frames between
    two frames of the same shot, copies of the frame at a cut, and copies after
    the last frame so the duration still matches the audio.
    """
    steps = interpolation_timesteps(mult)
    prev: Optional[np.ndarray] = None
    for cur in frames:
        if prev is not None:
            yield prev
            if is_scene_cut(prev, cur, scene_cut_threshold):
                for _ in steps:
                    yield prev
            else:
                for t in steps:
                    yield interpolate(prev, cur, t)
        prev = cur
    if prev is not None:
        yield prev
        for _ in steps:
            yield prev


def _read_frames(proc: subprocess.Popen, width: int, height: int):
    frame_bytes = width * height * 3
    assert proc.stdout is not None
    while True:
        buf = proc.stdout.read(frame_bytes)
        if not buf or len(buf) < frame_bytes:
            return
        yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)


def run_rife_framegen(
    src_path: str,
    dst_path: str,
    *,
    width: int,
    height: int,
    fps_in: float,
    mult: int,
    interpolate: InterpolateFn,
    video_encoder_args: Sequence[str],
    has_audio: bool,
    progress: Optional[Callable[[int], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> int:
    """Write ``src_path`` at ``fps_in * mult`` to ``dst_path``.

    Returns the number of frames written. Raises on FFmpeg failure or stop
    request; ``dst_path`` may then be partial and is the caller's to remove.
    """
    fps_out = fps_in * mult
    decode = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        src_path,
        "-map",
        "0:v:0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    encode = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps_out:.6f}",
        "-i",
        "pipe:0",
    ]
    if has_audio:
        encode += ["-i", src_path, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
    encode += list(video_encoder_args) + [dst_path]

    # Encoder errors go to a file: a full stderr pipe would block FFmpeg.
    with tempfile.TemporaryFile() as enc_log:
        dec = subprocess.Popen(
            decode, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        enc = subprocess.Popen(
            encode,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=enc_log,
        )
        written = 0
        try:
            assert enc.stdin is not None
            for frame in generate_frames(
                _read_frames(dec, width, height), mult, interpolate
            ):
                if should_stop is not None and should_stop():
                    raise RuntimeError("frame generation cancelled")
                enc.stdin.write(np.ascontiguousarray(frame).tobytes())
                written += 1
                if progress is not None:
                    progress(written)
            enc.stdin.close()
            enc_rc = enc.wait()
            dec_rc = dec.wait()
        except BaseException:
            for p in (dec, enc):
                if p.poll() is None:
                    p.kill()
            for p in (dec, enc):
                p.wait()
            raise
        if dec_rc != 0 or enc_rc != 0:
            enc_log.seek(0)
            detail = enc_log.read().decode("utf-8", "replace").strip()
            raise RuntimeError(
                f"FFmpeg failed (decode {dec_rc}, encode {enc_rc}): {detail[-500:]}"
            )
    if written == 0 or not os.path.isfile(dst_path):
        raise RuntimeError("frame generation produced no frames")
    return written
