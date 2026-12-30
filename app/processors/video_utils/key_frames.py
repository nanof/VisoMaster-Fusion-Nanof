"""How often a recording has a key frame.

A player can only jump to a key frame, or must decode every frame since the last one.
"""

from typing import Any, Mapping

DEFAULT_SECONDS = 4


def key_frame_seconds(control: Mapping[str, Any]) -> int:
    """Time between two key frames of a recording, from the settings."""
    try:
        seconds = int(control.get("KeyFrameIntervalSlider", DEFAULT_SECONDS))
    except (TypeError, ValueError):
        seconds = DEFAULT_SECONDS
    return max(1, min(10, seconds))


def key_frame_args(control: Mapping[str, Any], fps: float) -> list[str]:
    """FFmpeg output arguments, for the same time at any frame rate.

    ``fps`` is that of the video being written. For x264, x265 and NVENC.
    """
    seconds = key_frame_seconds(control)
    return [
        "-g",
        str(max(1, round(float(fps) * seconds))),
        "-forced-idr",
        "1",
        "-force_key_frames",
        f"expr:gte(t,n_forced*{seconds})",
    ]
