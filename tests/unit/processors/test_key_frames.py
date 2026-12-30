"""How often a recording has a key frame."""

import json
import shutil
import subprocess

import pytest

from app.processors.video_utils.key_frames import key_frame_args, key_frame_seconds


@pytest.mark.parametrize(
    "value, seconds",
    [(None, 4), ("1", 1), (3, 3), ("10", 10), ("bad", 4), (0, 1), (99, 10)],
)
def test_the_time_comes_from_the_settings(value, seconds):
    control = {} if value is None else {"KeyFrameIntervalSlider": value}
    assert key_frame_seconds(control) == seconds


def test_the_default_is_that_of_the_slider():
    from app.ui.widgets.actions import common_actions  # noqa: F401  (import order)
    from app.ui.widgets.settings_layout_data import SETTINGS_LAYOUT_DATA

    slider = next(
        group["KeyFrameIntervalSlider"]
        for group in SETTINGS_LAYOUT_DATA.values()
        if "KeyFrameIntervalSlider" in group
    )
    assert int(slider["default"]) == key_frame_seconds({})


@pytest.mark.parametrize("fps, frames", [(23.976, "72"), (25, "75"), (60.0, "180")])
def test_the_same_time_at_any_frame_rate(fps, frames):
    args = key_frame_args({"KeyFrameIntervalSlider": 3}, fps)
    assert args[args.index("-g") + 1] == frames
    assert args[args.index("-force_key_frames") + 1] == "expr:gte(t,n_forced*3)"


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="needs ffmpeg and ffprobe",
)
@pytest.mark.parametrize("encoder", ["libx264", "libx265"])
def test_ffmpeg_writes_a_key_frame_at_each_interval(tmp_path, encoder):
    path = str(tmp_path / "out.mp4")
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i"]
    command += ["testsrc=s=128x72:r=25:d=5", "-c:v", encoder, "-preset", "ultrafast"]
    command += key_frame_args({"KeyFrameIntervalSlider": 2}, 25)
    subprocess.run([*command, path], check=True, capture_output=True)
    probe = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries"]
    probe += ["packet=pts_time,flags", "-of", "json", path]
    packets = json.loads(subprocess.check_output(probe))["packets"]
    keys = [float(p["pts_time"]) for p in packets if p["flags"].startswith("K")]
    assert keys == pytest.approx([0, 2, 4], abs=0.01)
