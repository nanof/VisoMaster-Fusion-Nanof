"""NVDEC (PyNvVideoCodec) capture integration: fallback, read path and FOURCC."""

from __future__ import annotations

import shutil
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

import app.helpers.miscellaneous as misc_helpers
from app.processors.video_utils import nv_video_codec


class _FakeGpuCapture:
    """Minimal stand-in for NvVideoCapture (no CUDA needed)."""

    is_gpu_backed = True

    def __init__(self):
        self.calls = []
        self.pos = 0

    def set(self, prop_id, value):
        self.calls.append(("set", prop_id, value))
        if prop_id == cv2.CAP_PROP_POS_FRAMES:
            self.pos = int(value)
            return True
        return False

    def read_gpu(self, rotation=0, target_height=None):
        self.calls.append(("read_gpu", rotation, target_height))
        chw = torch.zeros((3, 4, 6), dtype=torch.uint8)
        chw[0] = 10  # R
        chw[1] = 20  # G
        chw[2] = 30  # B
        return True, chw

    def read(self):  # must not be used for GPU-backed captures
        raise AssertionError("read() should not be called")


def test_read_frame_uses_gpu_path_and_returns_bgr():
    cap = _FakeGpuCapture()
    ok, frame = misc_helpers.read_frame(
        cap, 0, preview_target_height=4, seek_to_frame_first=42
    )
    assert ok
    assert frame.shape == (4, 6, 3) and frame.flags["C_CONTIGUOUS"]
    assert tuple(frame[0, 0]) == (30, 20, 10)  # BGR
    assert ("set", cv2.CAP_PROP_POS_FRAMES, 42) in cap.calls
    assert ("read_gpu", 0, 4) in cap.calls


def test_keypoint_seek_falls_back_to_frame_seek_for_gpu_capture():
    cap = _FakeGpuCapture()
    ok, _ = misc_helpers.read_frame(
        cap,
        0,
        seek_to_frame_first=90,
        seek_msec_keypoint=True,
        seek_keypoint_fps=30.0,
    )
    assert ok
    assert cap.pos == 90
    assert all(c[1] != cv2.CAP_PROP_POS_MSEC for c in cap.calls if c[0] == "set")


def test_open_video_capture_respects_disabled_toggle(monkeypatch, tmp_path):
    def _fail(*_a, **_k):
        raise AssertionError("NVDEC must not be tried when the toggle is off")

    monkeypatch.setattr(nv_video_codec, "NvVideoCapture", _fail)
    window = SimpleNamespace(control={"PyNvVideoCodecDecodeToggle": False})
    cap = misc_helpers.open_video_capture(str(tmp_path / "missing.mp4"), window)
    assert isinstance(cap, cv2.VideoCapture)
    assert not misc_helpers.is_gpu_backed_capture(cap)


def test_open_video_capture_falls_back_when_nvdec_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(nv_video_codec, "is_pynv_available", lambda: True)

    def _boom(*_a, **_k):
        raise RuntimeError("unsupported codec")

    monkeypatch.setattr(nv_video_codec, "NvVideoCapture", _boom)
    cap = misc_helpers.open_video_capture(
        str(tmp_path / "x.mp4"), prefer_gpu=True, gpu_id=0
    )
    assert isinstance(cap, cv2.VideoCapture)


def test_preferences_use_compute_gpu():
    window = SimpleNamespace(
        control={},
        models_processor=SimpleNamespace(get_compute_cuda_device_id=lambda: 1),
    )
    assert misc_helpers.hardware_video_decode_preferences(window) == (True, 1)


def test_gpu_capture_reports_codec_fourcc():
    cap = object.__new__(nv_video_codec.NvVideoCapture)
    cap._lock = __import__("threading").RLock()
    cap._closed = False
    cap._orientation_auto = True
    cap._container_rotation = 0
    cap._codec_name = "av1"
    tag = misc_helpers.cv_fourcc_to_tag(cap.get(cv2.CAP_PROP_FOURCC))
    assert misc_helpers.is_av1_fourcc_tag(tag)


@pytest.mark.gpu
def test_real_nvdec_decodes_like_opencv(tmp_path):
    if not nv_video_codec.is_pynv_available():
        pytest.skip("PyNvVideoCodec/CUDA not available")
    import shutil
    import subprocess

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not in PATH")
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
            "-i", "testsrc2=size=320x240:rate=25", "-t", "4", "-c:v", "libx264",
            "-g", "50", "-pix_fmt", "yuv420p", str(clip),
        ],
        check=True,
    )  # fmt: skip
    nv = misc_helpers.open_video_capture(str(clip), prefer_gpu=True)
    assert misc_helpers.is_gpu_backed_capture(nv)
    ref = cv2.VideoCapture(str(clip))
    for target in (0, 37, 80):
        ok_a, a = misc_helpers.read_frame(ref, 0, seek_to_frame_first=target)
        ok_b, b = misc_helpers.read_frame(nv, 0, seek_to_frame_first=target)
        assert ok_a and ok_b and a.shape == b.shape
        # Same frame (colour matrices differ: OpenCV BT.601 vs NVDEC BT.709).
        assert np.abs(a.astype(int) - b.astype(int)).mean() < 12
    nv.release()
    ref.release()


class _FakeStream:
    cuda_stream = 0

    def synchronize(self):
        pass


def _verify_with_frames(monkeypatch, simple_frames, reference_frames):
    """Runs NvVideoCapture._verify_against_reference_decode on CPU fakes."""
    import contextlib

    monkeypatch.setattr(
        nv_video_codec.torch.cuda, "stream", lambda _s: contextlib.nullcontext()
    )

    class _Decoder:
        def Decode(self, packet):
            return [packet]

    class _Demuxer:
        def GetNvCodecId(self):
            return 0

        def __iter__(self):
            return iter(reference_frames)

    fake_nvc = SimpleNamespace(
        CreateDemuxer=lambda _p: _Demuxer(),
        CreateDecoder=lambda **_k: _Decoder(),
        OutputColorType=SimpleNamespace(RGBP=0),
    )

    cap = nv_video_codec.NvVideoCapture.__new__(nv_video_codec.NvVideoCapture)
    cap.media_path = "x.mkv"
    cap.gpu_id = 0
    cap._num_frames = len(simple_frames)
    cap._stream = _FakeStream()
    cap._decoder = SimpleNamespace(get_batch_frames=lambda n: simple_frames[:n])
    cap._verify_against_reference_decode(fake_nvc)


def _frames(values):
    return [torch.full((3, 4, 6), v, dtype=torch.uint8) for v in values]


def test_verify_accepts_matching_simple_decoder(monkeypatch):
    vals = [10, 20, 30, 40]
    _verify_with_frames(monkeypatch, _frames(vals), _frames(vals))


def test_verify_rejects_simple_decoder_stuck_on_grey_frame(monkeypatch):
    # SimpleDecoder bug seen with some H.264-in-MKV files: correct for a few
    # frames, then the same grey frame forever.
    with pytest.raises(RuntimeError, match="does not match"):
        _verify_with_frames(
            monkeypatch, _frames([10, 20, 122, 122]), _frames([10, 20, 30, 40])
        )


@pytest.mark.parametrize(
    ("header", "skips_nvdec"),
    [
        (b"\x1a\x45\xdf\xa3..V_MPEG4/ISO/AVC..", True),
        (b"\x1a\x45\xdf\xa3..V_MPEGH/ISO/HEVC..", False),
        (b"\x1a\x45\xdf\xa3..V_AV1..", False),
        (b"\x00\x00\x00\x20ftypisom..avc1..", False),
    ],
)
def test_only_h264_in_matroska_skips_nvdec(monkeypatch, tmp_path, header, skips_nvdec):
    path = tmp_path / "video.bin"
    path.write_bytes(header + b"\x00" * 64)
    opened = []
    monkeypatch.setattr(nv_video_codec, "is_pynv_available", lambda: True)
    monkeypatch.setattr(
        nv_video_codec,
        "NvVideoCapture",
        lambda p, gpu_id=None: opened.append(p) or "nvdec",
    )
    nv_video_codec.open_video_capture(str(path), prefer_gpu=True)
    assert opened == ([] if skips_nvdec else [str(path)])


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="needs ffmpeg and ffprobe",
)
@pytest.mark.parametrize(
    "size, written, tag, corrected",
    [
        ("1280x720", "bt709", "bt709", True),
        ("1280x720", "bt601", "rgb", False),  # the older recordings of this app
        ("1280x720", "bt709", None, True),  # no tag: HD size, HD colors
        ("640x360", "bt709", "bt709", True),
        ("640x360", "bt601", None, False),
        ("1280x720", "bt601", "smpte170m", False),
    ],
)
def test_opencv_reads_the_right_colors(
    tmp_path, monkeypatch, size, written, tag, corrected
):
    monkeypatch.setattr(nv_video_codec, "_correct_colors", lambda: True)
    path = str(tmp_path / "color.mp4")
    red, green, blue = 200, 60, 90
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i"]
    color = f"0x{red:02x}{green:02x}{blue:02x}"
    command += [f"color={color}:s={size}:r=25:d=0.2,format=gbrp"]
    command += ["-vf", f"scale=out_color_matrix={written}:out_range=tv,format=yuv420p"]
    command += ["-c:v", "libx264", "-crf", "1"]
    codes = {None: 2, "bt709": 1, "rgb": 0, "smpte170m": 6}
    command += ["-bsf:v", f"h264_metadata=matrix_coefficients={codes[tag]}"]
    subprocess.run([*command, path], check=True)

    cap = misc_helpers.open_video_capture(path, prefer_gpu=False)
    try:
        assert isinstance(cap, nv_video_codec.HdVideoCapture) is corrected
        ok, frame = cap.read()
    finally:
        cap.release()
    assert ok
    # OpenCV rounds by up to 3 levels; the wrong colors are 15 levels off.
    assert np.abs(frame.mean((0, 1)) - (blue, green, red)).max() < 4


@pytest.mark.parametrize("transfer", ["smpte2084", "arib-std-b67"])
@pytest.mark.parametrize("space", ["bt2020nc", "unknown", ""])
def test_hdr_videos_are_not_read_in_bt709(transfer, space):
    colors = nv_video_codec.VideoColors("yuv420p10le", 3840, 2160, space, transfer)
    assert not nv_video_codec.has_bt709_colors(colors)


def test_a_file_ffprobe_cannot_read_is_left_alone(tmp_path):
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"nothing")
    for name in (path, tmp_path / "missing.mp4"):
        colors = nv_video_codec.probe_video_colors(str(name))
        assert not nv_video_codec.has_bt709_colors(colors)


def test_the_color_option_acts_on_an_open_video(monkeypatch):
    raw = np.full((4, 4, 3), (90, 60, 200), np.uint8)
    cap = nv_video_codec.HdVideoCapture(
        SimpleNamespace(read=lambda: (True, raw.copy()))
    )
    for on in (True, False, True):
        monkeypatch.setattr(nv_video_codec, "_correct_colors", lambda on=on: on)
        assert np.array_equal(cap.read()[1], raw) is not on


@pytest.mark.parametrize(
    "control, on",
    [({}, True), ({"HdVideoColorsToggle": False}, False)],
)
def test_the_colors_are_corrected_unless_turned_off(control, on):
    from app.processors.video_processor import VideoProcessor

    vp = SimpleNamespace(main_window=SimpleNamespace(control=control))
    assert VideoProcessor._correct_colors(vp) is on


@pytest.mark.parametrize("playing", [False, True])
def test_the_color_option_forgets_the_frame_already_read(playing):
    from app.ui.widgets.actions import control_actions

    cleared = []
    window = SimpleNamespace(
        control={},
        video_processor=SimpleNamespace(
            file_type="video",
            processing=playing,
            _clear_single_frame_preview_caches=lambda: cleared.append(1),
        ),
    )
    control_actions.handle_correct_colors_toggle(window, False)
    assert window.control["HdVideoColorsToggle"] is False
    assert bool(cleared) is not playing
