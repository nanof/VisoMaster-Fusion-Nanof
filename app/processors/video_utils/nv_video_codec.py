"""Hardware video decoding (NVDEC) via optional NVIDIA PyNvVideoCodec.

Decode-only port of upstream ``nv_video_codec`` (VisoMaster-Fusion #389).
PyNvVideoCodec is optional: without it (or without CUDA, or for formats NVDEC
cannot decode) :func:`open_video_capture` transparently returns a regular
``cv2.VideoCapture``.

``NvVideoCapture`` mimics the subset of ``cv2.VideoCapture`` this app uses
(``read``/``get``/``set``/``isOpened``/``release``) and decodes on the GPU.
Besides the speed-up (AV1 in particular, which OpenCV decodes slowly on the
CPU and seeks very slowly), it converts with the BT.709 matrix, whereas
OpenCV's bundled FFmpeg always uses BT.601: ``HdVideoCapture`` corrects that.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_PYNV_CHECK_LOCK = threading.Lock()
_PYNV_AVAILABLE: Optional[bool] = None
_PYNV_MODULE: Any = None
_PYNV_MISSING_LOGGED: bool = False

# Cache ffprobe rotation metadata per (path, mtime_ns, size) to avoid repeated subprocesses.
_ROTATION_CACHE_LOCK = threading.Lock()
_ROTATION_CACHE: dict[Tuple[str, int, int], int] = {}
_ROTATION_CACHE_MAX = 256

# FOURCC reported for GPU captures so codec heuristics/metadata keep working.
_CODEC_FOURCC_TAGS = {"av1": "av01", "hevc": "hvc1", "h264": "avc1", "vp9": "vp09"}

# Open-time check of SimpleDecoder against PyNvVideoCodec's demuxer + decoder.
_VERIFY_FRAME_COUNT = 12
_VERIFY_MAX_MEAN_ABS_DIFF = 2.0

# The track list, with the codec, comes before the frames.
_MATROSKA_HEADER_BYTES = 256 * 1024


def reset_pynv_availability_cache() -> None:
    """Clears cached PyNvVideoCodec probe state (primarily for unit tests)."""
    global _PYNV_AVAILABLE, _PYNV_MODULE, _PYNV_MISSING_LOGGED
    with _PYNV_CHECK_LOCK:
        _PYNV_AVAILABLE = None
        _PYNV_MODULE = None
        _PYNV_MISSING_LOGGED = False


def is_pynv_available() -> bool:
    """Returns True when CUDA + optional PyNvVideoCodec are available and enabled."""
    global _PYNV_AVAILABLE, _PYNV_MODULE, _PYNV_MISSING_LOGGED

    if os.environ.get("VISOMASTER_DISABLE_PYNV", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        return False

    with _PYNV_CHECK_LOCK:
        if _PYNV_AVAILABLE is not None:
            return _PYNV_AVAILABLE

        if not torch.cuda.is_available():
            _PYNV_AVAILABLE = False
            return False

        try:
            import PyNvVideoCodec as nvc  # type: ignore[import-not-found]

            has_api = hasattr(nvc, "SimpleDecoder") and hasattr(nvc, "OutputColorType")
            _PYNV_MODULE = nvc if has_api else None
            _PYNV_AVAILABLE = bool(has_api)
        except Exception:
            _PYNV_MODULE = None
            _PYNV_AVAILABLE = False
            if not _PYNV_MISSING_LOGGED:
                _PYNV_MISSING_LOGGED = True
                print(
                    "[INFO] Optional package 'PyNvVideoCodec' is not installed; "
                    "using OpenCV video decoding."
                )

        return _PYNV_AVAILABLE


def _get_nvc() -> Any:
    if not is_pynv_available():
        raise RuntimeError("PyNvVideoCodec is not available in this environment.")
    return _PYNV_MODULE


def get_default_cuda_gpu_id(device: Any = None) -> int:
    """Resolves a CUDA GPU ordinal from a torch device/string or current CUDA device."""
    if device is not None:
        try:
            dev = torch.device(device)
            if dev.type == "cuda" and dev.index is not None:
                return int(dev.index)
        except Exception:
            pass
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            return int(torch.cuda.current_device())
    except Exception:
        pass
    return 0


def probe_video_rotation_ffprobe(media_path: str) -> int:
    """Probes video display rotation metadata (0, 90, 180, or 270 degrees).

    Unlike ``misc_helpers.get_video_rotation`` (which short-circuits to 0 when
    OpenCV supports ``CAP_PROP_ORIENTATION_AUTO``), NVDEC always decodes stored
    pixel orientation, so we query the container rotation tag once per file.
    """
    if not media_path or not os.path.isfile(media_path):
        return 0

    try:
        st = os.stat(media_path)
        cache_key = (os.path.abspath(media_path), st.st_mtime_ns, st.st_size)
    except OSError:
        cache_key = None

    if cache_key is not None:
        with _ROTATION_CACHE_LOCK:
            cached = _ROTATION_CACHE.get(cache_key)
            if cached is not None:
                return cached

    rotation = 0
    if shutil.which("ffprobe") is not None:
        try:
            cmd = [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_streams",
                "-select_streams",
                "v:0",
                str(media_path),
            ]
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=10,
                check=False,
            )
            if res.returncode == 0 and res.stdout:
                data = json.loads(res.stdout)

                def _find_rot(obj: Any) -> Any:
                    if isinstance(obj, dict):
                        for k, v in obj.items():
                            if k.lower() == "rotation":
                                return v
                            found = _find_rot(v)
                            if found is not None:
                                return found
                    elif isinstance(obj, list):
                        for item in obj:
                            found = _find_rot(item)
                            if found is not None:
                                return found
                    return None

                raw_rot = _find_rot(data)
                if raw_rot is not None:
                    # FFprobe displaymatrix.rotation is counter-clockwise (e.g. -90
                    # means rotate 90° clockwise to display upright). Negate to
                    # clockwise degrees so apply_gpu_rotation matches OpenCV's
                    # CAP_PROP_ORIENTATION_AUTO=1 and _apply_frame_rotation().
                    angle = (-int(round(float(raw_rot)))) % 360
                    if angle in (90, 180, 270):
                        rotation = angle
        except Exception:
            rotation = 0

    if cache_key is not None:
        with _ROTATION_CACHE_LOCK:
            if len(_ROTATION_CACHE) >= _ROTATION_CACHE_MAX:
                _ROTATION_CACHE.clear()
            _ROTATION_CACHE[cache_key] = rotation

    return rotation


def apply_gpu_rotation(tensor_chw: torch.Tensor, rotation: int) -> torch.Tensor:
    """Applies clockwise video rotation (90, 180, 270) to a ``[C, H, W]`` tensor."""
    angle = int(rotation) % 360
    if angle == 0:
        return tensor_chw
    # torch.rot90 rotates counter-clockwise for positive k; clockwise 90 deg = k=-1 (or 3).
    if angle == 90:
        return torch.rot90(tensor_chw, k=3, dims=(1, 2)).contiguous()
    if angle == 180:
        return torch.rot90(tensor_chw, k=2, dims=(1, 2)).contiguous()
    if angle == 270:
        return torch.rot90(tensor_chw, k=1, dims=(1, 2)).contiguous()
    return tensor_chw


def resize_gpu_chw(
    tensor_chw: torch.Tensor,
    target_height: int,
    target_width: Optional[int] = None,
) -> torch.Tensor:
    """Resizes a ``[C, H, W]`` uint8 CUDA tensor directly in VRAM.

    Matches ``misc_helpers.read_frame`` sizing rules (even-aligned width when
    computing from ``target_height``).
    """
    orig_h, orig_w = int(tensor_chw.shape[1]), int(tensor_chw.shape[2])
    if orig_h <= 0 or orig_w <= 0 or target_height <= 0:
        return tensor_chw

    if target_width is None:
        if target_height == orig_h:
            return tensor_chw
        aspect_ratio = orig_w / float(orig_h)
        out_w = int(target_height * aspect_ratio)
        if out_w % 2 != 0:
            out_w += 1
        out_w = max(2, out_w)
        out_h = int(target_height)
    else:
        out_h = int(target_height)
        out_w = int(target_width)
        if out_h == orig_h and out_w == orig_w:
            return tensor_chw

    is_downscale = out_h < orig_h or out_w < orig_w
    t_float = tensor_chw.unsqueeze(0).float()
    if is_downscale:
        resized = F.interpolate(
            t_float,
            size=(out_h, out_w),
            mode="area",
        )
    else:
        resized = F.interpolate(
            t_float,
            size=(out_h, out_w),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
    return resized.squeeze(0).clamp_(0, 255).to(torch.uint8).contiguous()


class NvVideoCapture:
    """``cv2.VideoCapture``-compatible GPU video decoder backed by PyNvVideoCodec.

    Decodes directly into GPU VRAM in planar RGB (``[3, H, W]`` ``uint8``) via
    ``PyNvVideoCodec.SimpleDecoder``.
    """

    is_gpu_backed: bool = True

    def __init__(self, media_path: str, gpu_id: Optional[int] = None) -> None:
        if not media_path or not os.path.isfile(media_path):
            raise FileNotFoundError(f"Video file not found: {media_path}")

        nvc = _get_nvc()
        torch.cuda.init()

        self.media_path = str(media_path)
        self.gpu_id = get_default_cuda_gpu_id() if gpu_id is None else int(gpu_id)
        self._lock = threading.RLock()
        self._closed = False
        self._orientation_auto = hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO")

        # Dedicated CUDA stream for decode + dlpack clone + optional GPU rotate/resize
        self._stream = torch.cuda.Stream(device=self.gpu_id)

        # Open NVDEC SimpleDecoder directly into VRAM as planar RGB (CHW uint8)
        self._decoder = nvc.SimpleDecoder(
            self.media_path,
            gpu_id=self.gpu_id,
            cuda_stream=self._stream.cuda_stream,
            use_device_memory=True,
            output_color_type=nvc.OutputColorType.RGBP,
        )

        meta = self._decoder.get_stream_metadata()
        self._stored_width = int(getattr(meta, "width", 0) or 0)
        self._stored_height = int(getattr(meta, "height", 0) or 0)
        self._num_frames = int(getattr(meta, "num_frames", 0) or 0)
        self._fps = float(getattr(meta, "average_fps", 0.0) or 0.0)
        self._bitrate_bps = float(getattr(meta, "bitrate", 0.0) or 0.0)
        self._codec_name = str(getattr(meta, "codec_name", "") or "")

        if (
            self._stored_width <= 0
            or self._stored_height <= 0
            or self._num_frames <= 0
            or self._fps <= 0.0
        ):
            self.release()
            raise RuntimeError(
                f"Invalid stream metadata from PyNvVideoCodec "
                f"({self._stored_width}x{self._stored_height}, "
                f"frames={self._num_frames}, fps={self._fps})"
            )

        # Probe container rotation so CAP_PROP_ORIENTATION_AUTO matches OpenCV behavior.
        self._container_rotation = probe_video_rotation_ffprobe(self.media_path)

        self._pos: int = 0
        self._needs_seek: bool = False
        self._seek_past_eof: bool = False

        # Sanity-verify that NVDEC actually decodes frame 0 cleanly (catches unsupported
        # pixel formats/profiles such as 4:2:2/10-bit/12-bit/ProRes immediately on open).
        try:
            with torch.cuda.stream(self._stream):
                test_batch = self._decoder.get_batch_frames(1)
                if not test_batch:
                    raise RuntimeError("PyNvVideoCodec returned empty batch on frame 0")
                test_tensor = torch.from_dlpack(test_batch[0])
                if test_tensor.ndim != 3 or int(test_tensor.shape[0]) != 3:
                    raise RuntimeError(
                        f"Unexpected decoded tensor shape: {tuple(test_tensor.shape)}"
                    )
                if test_tensor.dtype != torch.uint8:
                    raise RuntimeError(
                        f"Unsupported decoded tensor dtype: {test_tensor.dtype} (expected uint8)"
                    )
                del test_tensor, test_batch
            self._stream.synchronize()
            self._decoder.seek_to_index(0)
            self._verify_against_reference_decode(nvc)
            self._decoder.seek_to_index(0)
            self._pos = 0
            self._needs_seek = False
        except Exception:
            self.release()
            raise

    def _verify_against_reference_decode(self, nvc: Any) -> None:
        """Rejects files where ``SimpleDecoder`` returns wrong frames.

        With some H.264-in-MKV files ``SimpleDecoder`` decodes a few frames
        correctly and then keeps returning one grey frame (after any seek too),
        while PyNvVideoCodec's own demuxer + decoder decodes the same file
        correctly. Compare the first frames of both and raise on mismatch so
        :func:`open_video_capture` falls back to OpenCV.
        """
        n = min(_VERIFY_FRAME_COUNT, self._num_frames)
        if n < 2:
            return
        with torch.cuda.stream(self._stream):
            simple = [
                torch.from_dlpack(f).clone()
                for f in (self._decoder.get_batch_frames(n) or [])
            ]
            demuxer = nvc.CreateDemuxer(self.media_path)
            decoder = nvc.CreateDecoder(
                gpuid=self.gpu_id,
                codec=demuxer.GetNvCodecId(),
                cudacontext=0,
                cudastream=self._stream.cuda_stream,
                usedevicememory=True,
                outputColorType=nvc.OutputColorType.RGBP,
            )
            reference: list[torch.Tensor] = []
            for packet in demuxer:
                for f in decoder.Decode(packet):
                    reference.append(torch.from_dlpack(f).clone())
                if len(reference) >= n:
                    break
            del decoder, demuxer
            count = min(len(simple), len(reference))
            worst = 0.0
            for a, b in zip(simple[:count], reference[:count]):
                if a.shape != b.shape:
                    worst = float("inf")
                    break
                worst = max(worst, float((a.float() - b.float()).abs().mean()))
        self._stream.synchronize()
        if count < 2:
            return
        if worst > _VERIFY_MAX_MEAN_ABS_DIFF:
            raise RuntimeError(
                "SimpleDecoder output does not match the reference NVDEC decode "
                f"(mean abs diff {worst:.1f} over the first {count} frames)"
            )

    @property
    def codec_name(self) -> str:
        return self._codec_name

    def isOpened(self) -> bool:
        with self._lock:
            return not self._closed and self._decoder is not None

    def get(self, prop_id: int) -> float:
        with self._lock:
            if self._closed:
                return 0.0
            rot_swaps = self._orientation_auto and self._container_rotation in (90, 270)
            if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
                return float(self._stored_height if rot_swaps else self._stored_width)
            if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
                return float(self._stored_width if rot_swaps else self._stored_height)
            if prop_id == cv2.CAP_PROP_FPS:
                return float(self._fps)
            if prop_id == cv2.CAP_PROP_FRAME_COUNT:
                return float(self._num_frames)
            if prop_id == cv2.CAP_PROP_POS_FRAMES:
                return float(self._pos)
            if prop_id == cv2.CAP_PROP_FOURCC:
                tag = _CODEC_FOURCC_TAGS.get(self._codec_name.strip().lower())
                return float(cv2.VideoWriter_fourcc(*tag)) if tag else 0.0
            if prop_id == cv2.CAP_PROP_BITRATE:
                return (
                    float(self._bitrate_bps / 1000.0) if self._bitrate_bps > 0 else 0.0
                )
            if (
                hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO")
                and prop_id == cv2.CAP_PROP_ORIENTATION_AUTO
            ):
                return 1.0 if self._orientation_auto else 0.0
            return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        with self._lock:
            if self._closed or self._decoder is None:
                return False
            if (
                hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO")
                and prop_id == cv2.CAP_PROP_ORIENTATION_AUTO
            ):
                self._orientation_auto = bool(int(value))
                return True
            if prop_id == cv2.CAP_PROP_POS_FRAMES:
                target = int(round(value))
                if target < 0:
                    target = 0
                try:
                    self._decoder.seek_to_index(target)
                    self._pos = target
                    self._needs_seek = False
                    self._seek_past_eof = False
                    return True
                except Exception:
                    self._pos = target
                    if target >= self._num_frames:
                        self._needs_seek = False
                        self._seek_past_eof = True
                        return True
                    self._needs_seek = True
                    self._seek_past_eof = False
                    return False
            return False

    def read_gpu(
        self,
        rotation: int = 0,
        target_height: Optional[int] = None,
    ) -> Tuple[bool, Optional[torch.Tensor]]:
        """Decodes the next frame directly into VRAM as ``[3, H, W]`` RGB ``uint8``.

        Applies container auto-rotation (when enabled), optional explicit
        ``rotation`` (CCW metadata convention matching ``misc_helpers._apply_frame_rotation``
        when auto-orientation is off), and optional GPU resize to ``target_height``
        completely in VRAM, then synchronizes the decoder stream so the returned tensor
        is safe to consume on any downstream CUDA stream or worker thread.
        """
        with self._lock:
            if self._closed or self._decoder is None:
                return False, None
            if self._pos < 0 or self._seek_past_eof:
                return False, None

            try:
                if self._needs_seek:
                    self._decoder.seek_to_index(self._pos)
                    self._needs_seek = False

                with torch.cuda.stream(self._stream):
                    batch = self._decoder.get_batch_frames(1)
                    if not batch:
                        return False, None

                    decoded_frame = batch[0]
                    # Clone out of NVDEC's internal surface pool so downstream queues
                    # never alias or exhaust decoder surfaces.
                    tensor_chw = torch.from_dlpack(decoded_frame).clone()
                    del decoded_frame, batch

                    # Apply container display rotation when auto-orientation is enabled,
                    # avoiding double-rotation if caller also passed media_rotation.
                    if self._orientation_auto:
                        total_rot = self._container_rotation % 360
                    elif rotation:
                        # Caller rotation uses CCW metadata convention (same as
                        # misc_helpers._apply_frame_rotation); convert to CW.
                        total_rot = (-int(rotation)) % 360
                    else:
                        total_rot = 0
                    if total_rot != 0:
                        tensor_chw = apply_gpu_rotation(tensor_chw, total_rot)

                    if target_height is not None and target_height > 0:
                        tensor_chw = resize_gpu_chw(tensor_chw, int(target_height))

                # Ensure all decode/clone/rotate/resize ops finish before handing
                # the tensor across threads/CUDA streams.
                self._stream.synchronize()
                self._pos += 1
                if self._pos > self._num_frames:
                    self._num_frames = self._pos
                return True, tensor_chw
            except Exception as e:
                print(
                    f"[WARN] NvVideoCapture.read_gpu failed at frame {self._pos}: {e}"
                )
                return False, None

    def skip(self, count: int) -> int:
        """Decode and discard up to ``count`` frames; returns how many were passed.

        Far cheaper than a seek for short distances: a seek decodes again from the
        previous keyframe.
        """
        done = 0
        with self._lock:
            if self._closed or self._decoder is None or self._seek_past_eof:
                return 0
            try:
                if self._needs_seek:
                    self._decoder.seek_to_index(self._pos)
                    self._needs_seek = False
                with torch.cuda.stream(self._stream):
                    while done < count:
                        batch = self._decoder.get_batch_frames(min(16, count - done))
                        got = len(batch) if batch else 0
                        del batch
                        if got == 0:
                            break
                        done += got
                        self._pos += got
            except Exception as e:
                print(f"[WARN] NvVideoCapture.skip failed at frame {self._pos}: {e}")
        return done

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """``cv2.VideoCapture.read()`` compatibility returning CPU BGR uint8."""
        with self._lock:
            ok, tensor_chw = self.read_gpu(rotation=0, target_height=None)
            if not ok or tensor_chw is None:
                return False, None
            # Convert RGB [C, H, W] -> BGR [H, W, C] on GPU before downloading once
            with torch.cuda.stream(self._stream):
                bgr_hwc = tensor_chw[[2, 1, 0]].permute(1, 2, 0).contiguous()
                frame_bgr = bgr_hwc.cpu().numpy()
            self._stream.synchronize()
            del tensor_chw, bgr_hwc
            return True, frame_bgr

    def release(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            dec = self._decoder
            self._decoder = None
            if dec is not None:
                try:
                    self._stream.synchronize()
                except Exception:
                    pass
                del dec

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


def is_h264_in_matroska(media_path: str) -> bool:
    """Whether this is a Matroska file with H.264 video, read from its header.

    ``SimpleDecoder`` cannot index the frames of these files: sooner or later it reads
    the whole file (seconds to half a minute) and returns the wrong frame. Opening one
    can look fine and fail later, so checking the first frames is slow and not enough.
    HEVC, AV1 and VP9 in the same container work.
    """
    try:
        with open(media_path, "rb") as media_file:
            header = media_file.read(_MATROSKA_HEADER_BYTES)
    except OSError:
        return False
    return header.startswith(b"\x1a\x45\xdf\xa3") and b"V_MPEG4/ISO/AVC" in header


@dataclass(frozen=True)
class VideoColors:
    """What decides the colors of a video, as ffprobe reports it."""

    pix_fmt: str = ""
    width: int = 0
    height: int = 0
    space: str = ""
    transfer: str = ""


_COLORS_CACHE_MAX = 64
_colors_cache: dict[tuple[str, int, int], VideoColors] = {}
_colors_cache_lock = threading.Lock()


def probe_video_colors(media_path: str) -> VideoColors:
    """Color tags of the video stream; empty when they cannot be read."""
    try:
        stat = os.stat(media_path)
    except OSError:
        return VideoColors()
    key = (str(media_path), stat.st_mtime_ns, stat.st_size)
    with _colors_cache_lock:
        known = _colors_cache.get(key)
    if known is not None:
        return known

    popen_kw: dict[str, Any] = {}
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        popen_kw["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=pix_fmt,width,height,color_space,color_transfer",
                "-of",
                "json",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            **popen_kw,
        )
        stream = json.loads(result.stdout)["streams"][0]
        colors = VideoColors(
            pix_fmt=str(stream.get("pix_fmt") or "").lower(),
            width=int(stream.get("width") or 0),
            height=int(stream.get("height") or 0),
            space=str(stream.get("color_space") or "").lower(),
            transfer=str(stream.get("color_transfer") or "").lower(),
        )
    except (OSError, subprocess.SubprocessError, ValueError, LookupError, TypeError):
        return VideoColors()
    with _colors_cache_lock:
        if len(_colors_cache) >= _COLORS_CACHE_MAX:
            _colors_cache.clear()
        _colors_cache[key] = colors
    return colors


def has_bt709_colors(colors: VideoColors) -> bool:
    """Tells if a video has HD colors; without a tag, its size decides, as in players."""
    if not colors.pix_fmt.startswith(("yuv", "nv", "p0")):
        return False
    if colors.space == "gbr":
        # Not possible in a YUV video: it is how this app tagged its SDR recordings
        # until the end of 2026, which FFmpeg wrote in BT.601.
        return False
    if colors.space and colors.space != "unknown":
        return colors.space == "bt709"
    if colors.pix_fmt.startswith("yuvj"):
        return False
    if colors.transfer in ("smpte2084", "arib-std-b67"):  # HDR: BT.2020 colors
        return False
    return colors.width >= 1280 or colors.height > 576


# OpenCV reads every video with the BT.601 colors of SD video. This matrix undoes that
# and applies the BT.709 colors of HD video, on ``B, G, R`` pixels.
_BT601_TO_BT709_BGR = np.array(
    [
        [1.04180, -0.02769, -0.01411],
        [0.05840, 0.84505, 0.09655],
        [-0.01405, -0.07235, 1.08640],
    ],
    dtype=np.float32,
)


def _always() -> bool:
    return True


# Asked at every frame, so the option also acts while a video plays.
_correct_colors: Callable[[], bool] = _always


def set_correct_colors_source(wanted: Callable[[], bool]) -> None:
    """Gives the function that tells if Correct SDR Video Colors is on."""
    global _correct_colors
    _correct_colors = wanted


class HdVideoCapture:
    """OpenCV video reader that returns the right colors for BT.709 videos.

    It holds the reader: a Python subclass of ``cv2.VideoCapture`` crashes when freed.
    """

    def __init__(self, capture: cv2.VideoCapture) -> None:
        self._capture = capture

    def __getattr__(self, name: str) -> Any:
        return getattr(self._capture, name)

    def read(self, *args: Any) -> Tuple[bool, Optional[np.ndarray]]:
        ok, frame = self._capture.read(*args)
        if not ok or frame is None or not _correct_colors():
            return ok, frame
        if frame.ndim == 3 and frame.shape[2] == 3:
            frame = cv2.transform(frame, _BT601_TO_BT709_BGR)
        return ok, frame


def open_video_capture(
    media_path: str,
    prefer_gpu: bool = True,
    gpu_id: Optional[int] = None,
) -> Union[NvVideoCapture, cv2.VideoCapture, HdVideoCapture]:
    """Opens a video file using NVDEC (``NvVideoCapture``) with OpenCV fallback.

    Falls back automatically to ``cv2.VideoCapture`` when:
    - ``prefer_gpu`` is False
    - CUDA or optional ``PyNvVideoCodec`` is unavailable (macOS, CPU, AMD/Intel GPUs, un-updated venv)
    - The file uses an unsupported codec/pixel format/container (e.g., ProRes, FFV1)
    - The file is H.264 in Matroska (see :func:`is_h264_in_matroska`)
    """
    if (
        prefer_gpu
        and media_path
        and is_pynv_available()
        and not is_h264_in_matroska(media_path)
    ):
        try:
            return NvVideoCapture(media_path, gpu_id=gpu_id)
        except Exception as e:
            print(
                f"[INFO] PyNvVideoCodec unavailable for '{os.path.basename(str(media_path))}' "
                f"({e}); falling back to OpenCV VideoCapture."
            )

    cap_cv = cv2.VideoCapture(media_path)
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap_cv.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if cap_cv.isOpened() and has_bt709_colors(probe_video_colors(str(media_path))):
        return HdVideoCapture(cap_cv)
    return cap_cv
