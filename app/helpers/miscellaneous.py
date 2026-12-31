import copy
import math
import os
import sys
import shutil
import cv2
import time
from bisect import bisect_left, bisect_right
from collections import UserDict, OrderedDict
from dataclasses import dataclass
import hashlib
import numpy as np
from functools import wraps
from datetime import datetime
from pathlib import Path
from torchvision.transforms import v2
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)
import threading
import subprocess
import json

import torch
from PIL import Image
from skimage import transform as trans

from app.helpers.gpu_frame import GpuFrame
from app.helpers.screen_capture import ScreenCaptureSource

# --- Global Scope ---

# Scaling transforms cache — bounded LRU so long sessions with many interpolation
# setting changes cannot grow this indefinitely.  In practice 2–5 entries are used.
_transform_cache: OrderedDict = OrderedDict()
_TRANSFORM_CACHE_MAX = 32
image_extensions = (
    ".jpg",
    ".jpeg",
    ".jpe",
    ".png",
    ".webp",
    ".tif",
    ".tiff",
    ".jp2",
    ".exr",
    ".hdr",
    ".ras",
    ".pnm",
    ".ppm",
    ".pgm",
    ".pbm",
    ".pfm",
)
video_extensions = (
    ".mp4",
    ".avi",
    ".mkv",
    ".mov",
    ".wmv",
    ".flv",
    ".webm",
    ".m4v",
    ".3gp",
    ".gif",
)

# Target media list: max longer edge for cached thumbnails and QPixmap extraction.
# Bump THUMBNAIL_CACHE_TAG when changing THUMBNAIL_MAX_EDGE_PX so old low-res files are not reused.
THUMBNAIL_MAX_EDGE_PX = 320
THUMBNAIL_CACHE_TAG = "e320"


def rgb_hwc_uint8_numpy_to_torch_chw(
    frame_rgb: np.ndarray,
    device: torch.device | str,
    *,
    pin_host_for_cuda: bool = True,
) -> torch.Tensor:
    """
    HWC uint8 RGB (feeder / detection) → CHW uint8 on ``device``.

    PERF-004: on CUDA, copy through a **pinned** host staging buffer so the
    subsequent ``.to(device, non_blocking=True)`` can overlap with the GPU.
    Disable via ``VISIOMASTER_DISABLE_PINNED_H2D=1`` if troubleshooting transfers.
    """
    if frame_rgb.ndim != 3 or int(frame_rgb.shape[2]) != 3:
        raise ValueError("frame_rgb must be HWC with 3 channels (RGB uint8)")
    if not isinstance(device, torch.device):
        device = torch.device(device)
    use_cuda = device.type == "cuda" and torch.cuda.is_available()
    disable_pin = os.environ.get("VISIOMASTER_DISABLE_PINNED_H2D", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if not use_cuda or disable_pin or not pin_host_for_cuda:
        t = torch.from_numpy(np.ascontiguousarray(frame_rgb)).to(
            device, non_blocking=use_cuda
        )
        return t.permute(2, 0, 1).contiguous()
    h, w, _c = frame_rgb.shape
    staged = torch.empty((h, w, 3), dtype=torch.uint8, pin_memory=True)
    staged.copy_(torch.from_numpy(np.ascontiguousarray(frame_rgb)))
    return staged.to(device, non_blocking=True).permute(2, 0, 1).contiguous()


def bgr_uint8_to_rgb_contiguous(frame_bgr: np.ndarray) -> np.ndarray:
    """
    OpenCV BGR ``uint8`` HWC image → row-major RGB ``uint8``.

    Prefer this over ``np.ascontiguousarray(frame_bgr[..., ::-1])`` for video
    frames: ``cvtColor`` uses an optimized channel-reorder path instead of a
    strided slice plus a generic contiguous copy.
    """
    if frame_bgr.dtype != np.uint8:
        frame_bgr = np.ascontiguousarray(frame_bgr, dtype=np.uint8)
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def rgb_uint8_to_bgr_contiguous(frame_rgb: np.ndarray) -> np.ndarray:
    """RGB ``uint8`` HWC → OpenCV BGR ``uint8`` (contiguous)."""
    if frame_rgb.dtype != np.uint8:
        frame_rgb = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
    return cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)


def detector_input_size_from_control(control: Mapping[str, Any]) -> Tuple[int, int]:
    """
    Square letterbox side for `run_detect` (UI: Detector internal size).
    Lower values improve FPS; very low sizes miss small faces.
    RetinaFace/SCRFD: ``run_detect`` snaps to the exported model's fixed input
    when it differs from the UI value (binding a smaller tensor than the TRT/ONNX
    engine expects can hang playback).

    Optional ``PerformanceFastDetectEnableToggle`` + ``PerformanceFastDetectCapSideSelection``
    clamp the effective side further (trade quality for feeder FPS).
    """
    raw = control.get("DetectorInternalSizeSelection", 512)
    try:
        side = int(str(raw).strip())
    except (TypeError, ValueError):
        side = 512
    side = max(128, min(640, side))
    if control.get("PerformanceFastDetectEnableToggle", False):
        cap_raw = control.get("PerformanceFastDetectCapSideSelection", "384")
        try:
            cap = int(str(cap_raw).strip())
        except (TypeError, ValueError):
            cap = 384
        cap = max(128, min(640, cap))
        side = min(side, cap)
    return (side, side)


# --- Class Definitions ---


class ThumbnailManager:
    """
    Manages the creation, storage, and retrieval of media file thumbnails.

    This class encapsulates all thumbnail-related logic, such as hashing filenames,
    managing the thumbnail storage directory, and generating thumbnail images from
    video frames or images.
    """

    def __init__(self, thumbnail_dir: str = ".thumbnails"):
        """
        Initializes the ThumbnailManager.

        Args:
            thumbnail_dir (str): The name of the directory to store thumbnails,
                                 created in the current working directory.
        """
        self.thumbnail_dir = os.path.join(os.getcwd(), thumbnail_dir)
        self._lock = threading.Lock()
        self._ensure_directory()

    def _ensure_directory(self) -> None:
        """
        Ensures that the thumbnail storage directory exists.
        This is a private method called during initialization.
        """
        os.makedirs(self.thumbnail_dir, exist_ok=True)

    def _get_file_hash(self, file_path: str) -> str:
        """
        Generates a unique hash for a file based on its name and size.

        Args:
            file_path (str): The absolute path to the file.

        Returns:
            str: A unique MD5 hash string for the file.
        """
        name = os.path.basename(file_path)
        file_size = os.path.getsize(file_path)
        hash_input = f"{name}_{file_size}_{THUMBNAIL_CACHE_TAG}"
        return hashlib.md5(hash_input.encode("utf-8")).hexdigest()

    def get_thumbnail_path(self, file_path: str) -> Tuple[str, str]:
        """
        Generates the potential paths for a thumbnail (PNG and JPG).

        Args:
            file_path (str): The path to the original media file.

        Returns:
            tuple[str, str]: A tuple containing the ideal PNG path and the fallback JPG path.
        """
        file_hash = self._get_file_hash(file_path)
        png_path = os.path.join(self.thumbnail_dir, f"{file_hash}.png")
        jpg_path = os.path.join(self.thumbnail_dir, f"{file_hash}.jpg")
        return png_path, jpg_path

    def find_existing_thumbnail(self, file_path: str) -> str | None:
        """
        Checks for an existing thumbnail file (PNG or JPG) and returns its path.

        Args:
            file_path (str): The path to the original media file.

        Returns:
            str | None: The path to the existing thumbnail, or None if it doesn't exist.
        """
        png_path, jpg_path = self.get_thumbnail_path(file_path)
        with self._lock:
            if os.path.exists(png_path):
                return png_path
            if os.path.exists(jpg_path):
                return jpg_path
        return None

    def create_thumbnail(self, frame: np.ndarray, file_path: str) -> None:
        """
        Saves a given frame as an optimized thumbnail image.

        It tries to save as a high-quality PNG. If the PNG is too large,
        it falls back to an optimized JPEG.

        Args:
            frame (np.ndarray): The image frame (from OpenCV) to save.
            file_path (str): The path of the *original media file* to generate the thumbnail name.
        """
        png_path, jpg_path = self.get_thumbnail_path(file_path)

        # Color format conversion to avoid errors
        if len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)

        height, width, _ = frame.shape
        width, height = get_scaled_resolution(
            media_width=width,
            media_height=height,
            max_height=THUMBNAIL_MAX_EDGE_PX,
            max_width=THUMBNAIL_MAX_EDGE_PX,
        )

        width, height = max(1, width), max(1, height)
        resized_frame = cv2.resize(
            frame, (width, height), interpolation=cv2.INTER_LANCZOS4
        )

        try:
            with self._lock:
                cv2.imwrite(png_path, resized_frame)
            if os.path.getsize(png_path) > 30 * 1024:  # If PNG is > 30KB
                os.remove(png_path)
                raise Exception("PNG file too large, falling back to JPEG.")
        except Exception:
            jpeg_params = [
                cv2.IMWRITE_JPEG_QUALITY,
                98,
                cv2.IMWRITE_JPEG_OPTIMIZE,
                1,
                cv2.IMWRITE_JPEG_PROGRESSIVE,
                1,
            ]
            with self._lock:
                cv2.imwrite(jpg_path, resized_frame, jpeg_params)


class DFMModelManager:
    """
    Manages the discovery and retrieval of DeepFace Model (DFM) files.

    This class scans a specified directory for .dfm and .onnx model files,
    making them available for use in the application, for example, in UI dropdowns.
    """

    def __init__(self, models_path: str = "./model_assets/dfm_models"):
        """
        Initializes the DFMModelManager.

        Args:
            models_path (str): The path to the directory containing DFM model files.
        """
        self.models_path = models_path
        self.models_data: Dict[str, str] = {}
        self.refresh_models()

    def refresh_models(self) -> None:
        """
        Scans the model directory and updates the internal dictionary of found models.
        """
        self.models_data.clear()
        if not os.path.isdir(self.models_path):
            print(f"[WARN] DFM models directory not found at: {self.models_path}")
            return

        for dfm_file in os.listdir(self.models_path):
            if dfm_file.endswith((".dfm", ".onnx")):
                self.models_data[dfm_file] = os.path.join(self.models_path, dfm_file)

    def get_models_data(self) -> dict:
        """Returns the dictionary mapping model filenames to their full paths."""
        return self.models_data

    def get_selection_values(self) -> list:
        """Returns a list of model filenames for use in selection widgets."""
        return list(self.models_data.keys())

    def get_default_value(self) -> str:
        """Returns the filename of the first model found, or an empty string."""
        dfm_values = self.get_selection_values()
        return dfm_values[0] if dfm_values else ""


def migrate_legacy_swapper_res_auto(parameters: dict) -> None:
    """Fold the removed Auto toggle into SwapperResSelection.

    SwapperResAutoSelectEnableToggle used to live next to a fixed 128/256/384/512
    combo. The combo now has an Auto option, but the old key is still honoured in
    saved workspaces. If we keep reading it, the UI can show 128 while Inswapper
    actually runs Auto. Promote the toggle into the combo and drop the ghost key.
    """
    if "SwapperResAutoSelectEnableToggle" not in parameters:
        return
    legacy_on = bool(parameters.pop("SwapperResAutoSelectEnableToggle"))
    if legacy_on:
        parameters["SwapperResSelection"] = "Auto"


# Datatype used for storing parameter values
# Major use case for subclassing this is to fallback to a default value, when trying to access value from a non-existing key
# Helps when saving/importing workspace or parameters from external file after a future update including new Parameter widgets
class ParametersDict(UserDict):
    def __init__(self, parameters, default_parameters: dict):
        src = parameters.data if isinstance(parameters, UserDict) else parameters
        if isinstance(src, dict):
            migrate_legacy_swapper_res_auto(src)
        super().__init__(parameters)
        self._default_parameters = default_parameters

    def __getitem__(self, key):
        try:
            return self.data[key]
        except KeyError:
            self.__setitem__(key, self._default_parameters[key])
            return self._default_parameters[key]

    def get(self, key, default=None):
        # Python 3.12's UserDict.get() checks `key in self` (the stored data only)
        # and so skips the default-parameter fallback of __getitem__. Older Pythons
        # went through __getitem__. Resolve defaults again, without storing them,
        # since workers read these dicts from other threads.
        if key in self.data:
            return self.data[key]
        if key in self._default_parameters:
            val = self._default_parameters[key]
            # Never hand out the shared default list/dict itself.
            if isinstance(val, (int, float, str, bool, bytes, type(None))):
                return val
            return copy.deepcopy(val)
        return default


def copy_mapping_data(value: object) -> dict[str, Any]:
    """Return a plain dict copy when *value* is any mapping-like object.

    This preserves `ParametersDict` and other `Mapping` subclasses while keeping
    non-mapping inputs on a safe empty-dict fallback.
    """
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def coerce_similarity_threshold(
    raw: Any, default_params: Mapping[str, Any], *, fallback: float = 60.0
) -> float:
    """Coerce SimilarityThresholdSlider to float (UI / jobs may store str)."""
    try:
        return float(raw)
    except (TypeError, ValueError):
        try:
            return float(default_params["SimilarityThresholdSlider"])
        except (TypeError, ValueError, KeyError):
            return fallback


def _embedding_ok_for_similarity_match(embedding: Any) -> bool:
    if embedding is None:
        return False
    if not isinstance(embedding, np.ndarray):
        return False
    if embedding.size == 0:
        return False
    flat = np.ravel(embedding)
    return bool(np.all(np.isfinite(flat)))


def is_detected_face_eligible_for_matching(
    kps: np.ndarray | None,
    bbox: np.ndarray | None,
    min_face_pixels: int,
) -> bool:
    """Return True when a detected face is valid enough for matching.

    This mirrors the standard frame-worker gate used before recognition and
    matching: keypoints must exist and be finite, and the shortest bbox side
    must meet the minimum face-size threshold.
    """
    if kps is None or kps.size == 0:
        return False
    if np.any(np.isnan(kps)) or np.any(np.isinf(kps)):
        return False
    if bbox is None or bbox.size < 4:
        return False

    shortest_side = min(float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1]))
    return shortest_side >= float(min_face_pixels)


def find_best_target_match(
    detected_embedding: Optional[np.ndarray],
    models_processor: Any,
    target_faces: Mapping[object, Any],
    face_parameters: Mapping[str, object],
    default_params: Mapping[str, Any],
    recognition_model: str,
) -> tuple[Any | None, ParametersDict | None, float]:
    """Return the best matching target face for a detected embedding.

    The caller supplies the current face-parameter mapping and default params so
    this helper can apply the same per-face threshold logic everywhere it is
    used, including playback/render and issue scans.
    """
    best_target = None
    best_params_pd = None
    highest_sim = -1.0
    default_params_dict = dict(default_params)

    if not _embedding_ok_for_similarity_match(detected_embedding):
        return None, None, -1.0

    for target_id, target_face in target_faces.items():
        face_id_str = str(getattr(target_face, "face_id", target_id))
        raw_face_params = face_parameters.get(face_id_str)
        if raw_face_params is None:
            raw_face_params = face_parameters.get(str(target_id))
        face_specific_params = copy_mapping_data(raw_face_params)
        current_params_pd = ParametersDict(face_specific_params, default_params_dict)
        target_embedding = target_face.get_embedding(recognition_model)
        if not isinstance(target_embedding, np.ndarray) or target_embedding.size == 0:
            continue

        sim = models_processor.findCosineDistance(detected_embedding, target_embedding)
        thr = coerce_similarity_threshold(
            current_params_pd["SimilarityThresholdSlider"], default_params_dict
        )
        if sim >= thr and sim > highest_sim:
            highest_sim = sim
            best_target = target_face
            best_params_pd = current_params_pd

    return best_target, best_params_pd, highest_sim


def count_issue_scan_frames(
    scan_ranges: Sequence[tuple[int, int]],
    dropped_frames: Collection[int],
) -> int:
    """Count scan frames after excluding dropped render frames.

    This keeps issue-scan progress and summary stats aligned with the frames that
    render/output will actually keep.
    """
    normalized_ranges = normalize_issue_scan_ranges(scan_ranges)
    normalized_dropped = sorted({int(frame) for frame in dropped_frames})
    total_frames = 0

    for start_frame, end_frame in normalized_ranges:
        normalized_start = int(start_frame)
        normalized_end = int(end_frame)
        if normalized_end < normalized_start:
            continue

        dropped_in_range = bisect_right(
            normalized_dropped, normalized_end
        ) - bisect_left(normalized_dropped, normalized_start)
        total_frames += (normalized_end - normalized_start + 1) - dropped_in_range

    return total_frames


def normalize_issue_scan_ranges(
    scan_ranges: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return chronologically sorted, overlap-merged scan ranges."""
    normalized: list[tuple[int, int]] = []

    for start_frame, end_frame in scan_ranges:
        normalized_start = int(start_frame)
        normalized_end = int(end_frame)
        if normalized_end < normalized_start:
            continue
        normalized.append((normalized_start, normalized_end))

    if not normalized:
        return []

    normalized.sort()
    merged_ranges: list[tuple[int, int]] = [normalized[0]]

    for start_frame, end_frame in normalized[1:]:
        previous_start, previous_end = merged_ranges[-1]
        if start_frame <= previous_end:
            merged_ranges[-1] = (previous_start, max(previous_end, end_frame))
        else:
            merged_ranges.append((start_frame, end_frame))

    return merged_ranges


# --- Function Definitions ---


def get_scaling_transforms(control_params: dict) -> tuple:
    """
    Creates and caches a set of image scaling transformations based on control parameters.

    This function acts as a performance optimization. Creating transform objects can be
    resource-intensive. This function generates a unique key based on the current
    interpolation settings, checks if the transforms for these settings already exist
    in a cache (`_transform_cache`), and returns them if so. Otherwise, it creates
    the new set of transforms, caches them, and then returns them.

    Args:
        control_params (dict): A dictionary containing user-configurable settings,
                               including various interpolation mode selections.

    Returns:
        tuple: A large tuple containing various configured `torchvision.transforms.v2.Resize`
               objects and interpolation mode enums for different parts of the image
               processing pipeline.
    """
    # A unique key is created from all relevant control parameters.
    # This key represents a specific combination of user settings.
    config_key = (
        control_params.get("get_cropped_face_kpsTypeSelection", "BILINEAR"),
        control_params.get("original_face_128_384TypeSelection", "BILINEAR"),
        control_params.get("original_face_512TypeSelection", "BILINEAR"),
        control_params.get("UntransformTypeSelection", "BILINEAR"),
        control_params.get("ScalebackFrameTypeSelection", "BILINEAR"),
        control_params.get("expression_faceeditor_t256TypeSelection", "BILINEAR"),
        control_params.get("expression_faceeditor_backTypeSelection", "BILINEAR"),
        control_params.get("block_shiftTypeSelection", "NEAREST"),
        control_params.get("AntialiasTypeSelection", "False"),
    )

    # Performance check: If this exact configuration is already in the cache, return it immediately.
    if config_key in _transform_cache:
        _transform_cache.move_to_end(config_key)  # refresh LRU position
        return _transform_cache[config_key]

    # --- If not cached, create the new set of transforms ---

    # Map user-friendly string names to the actual PyTorch interpolation objects.
    interpolation_map = {
        "NEAREST": v2.InterpolationMode.NEAREST,
        "BILINEAR": v2.InterpolationMode.BILINEAR,
        "BICUBIC": v2.InterpolationMode.BICUBIC,
    }
    interpolation_get_cropped_face_kps = interpolation_map.get(
        control_params.get("get_cropped_face_kpsTypeSelection", "BILINEAR")
    )
    interpolation_original_face_128_384 = interpolation_map.get(
        control_params.get("original_face_128_384TypeSelection", "BILINEAR")
    )
    interpolation_original_face_512 = interpolation_map.get(
        control_params.get("original_face_512TypeSelection", "BILINEAR")
    )
    interpolation_Untransform = interpolation_map.get(
        control_params.get("UntransformTypeSelection", "BILINEAR")
    )
    interpolation_scaleback = interpolation_map.get(
        control_params.get("ScalebackFrameTypeSelection", "BILINEAR")
    )
    interpolation_expression_faceeditor_t256 = interpolation_map.get(
        control_params.get("expression_faceeditor_t256TypeSelection", "BILINEAR")
    )
    interpolation_expression_faceeditor_back = interpolation_map.get(
        control_params.get("expression_faceeditor_backTypeSelection", "BILINEAR")
    )

    interpolation_block_shift_map = {
        "NEAREST": "nearest",
        "BILINEAR": "bilinear",
        "BICUBIC": "bicubic",
    }
    interpolation_block_shift = interpolation_block_shift_map.get(
        control_params.get("block_shiftTypeSelection", "NEAREST")
    )

    antialias_method = control_params.get("AntialiasTypeSelection", "False") == "True"

    # Create the specific Resize transform objects with the selected settings.
    t256_face = v2.Resize(
        (256, 256),
        interpolation=interpolation_expression_faceeditor_t256,
        antialias=antialias_method,
    )
    t512 = v2.Resize(
        (512, 512),
        interpolation=interpolation_original_face_512,
        antialias=antialias_method,
    )
    t384 = v2.Resize(
        (384, 384),
        interpolation=interpolation_original_face_128_384,
        antialias=antialias_method,
    )
    t256 = v2.Resize(
        (256, 256),
        interpolation=interpolation_original_face_128_384,
        antialias=antialias_method,
    )
    t128 = v2.Resize(
        (128, 128),
        interpolation=interpolation_original_face_128_384,
        antialias=antialias_method,
    )

    # Store the entire collection of new transforms in a tuple.
    result = (
        t512,
        t384,
        t256,
        t128,
        interpolation_get_cropped_face_kps,
        interpolation_original_face_128_384,
        interpolation_original_face_512,
        interpolation_Untransform,
        interpolation_scaleback,
        t256_face,
        interpolation_expression_faceeditor_back,
        interpolation_block_shift,
    )

    # Save the result in the cache before returning it.
    # Evict the oldest entry first if the cache is at capacity (LRU).
    if len(_transform_cache) >= _TRANSFORM_CACHE_MAX:
        _transform_cache.popitem(last=False)
    _transform_cache[config_key] = result

    return result


def absoluteFilePaths(directory: str, include_subfolders=False):
    if include_subfolders:
        for dirpath, _, filenames in os.walk(directory):
            for f in filenames:
                yield os.path.abspath(os.path.join(dirpath, f))
    else:
        for filename in os.listdir(directory):
            file_path = os.path.join(directory, filename)
            if os.path.isfile(file_path):
                yield file_path


def truncate_text(text):
    if len(text) >= 35:
        return f"{text[:32]}..."
    return text


def get_video_files(folder_name, include_subfolders=False):
    return [
        f
        for f in absoluteFilePaths(folder_name, include_subfolders)
        if f.lower().endswith(video_extensions)
    ]


def get_image_files(folder_name, include_subfolders=False):
    return [
        f
        for f in absoluteFilePaths(folder_name, include_subfolders)
        if f.lower().endswith(image_extensions)
    ]


def is_image_file(file_name: str):
    return file_name.lower().endswith(image_extensions)


def is_video_file(file_name: str):
    return file_name.lower().endswith(video_extensions)


def is_file_exists(file_path: str) -> bool:
    if not file_path:
        return False
    return Path(file_path).is_file()


def get_file_type(file_name):
    if is_image_file(file_name):
        return "image"
    if is_video_file(file_name):
        return "video"
    return None


@dataclass(frozen=True)
class MediaMetadata:
    """Metadata used to sort and filter the target media list.

    Populated by ``probe_media_metadata()`` in the loader thread so the GUI
    thread never opens a media file just to sort the list.
    """

    width: int = 0
    height: int = 0
    total_frames: int = 0
    frame_rate: float = 0.0
    bitrate_kbits: float = 0.0

    @property
    def pixels(self) -> int:
        return int(self.width) * int(self.height)


# Opening every video with OpenCV just for its properties dominates workspace load
# time with many target videos, so video probes are persisted across sessions.
_MEDIA_METADATA_CACHE_PATH = os.path.join(
    os.getcwd(), ".thumbnails", "media_metadata_cache.json"
)
_media_metadata_cache: Optional[Dict[str, list]] = None
_media_metadata_cache_dirty = False
_media_metadata_cache_lock = threading.Lock()


def _media_metadata_cache_key(media_file_path) -> Optional[str]:
    try:
        st = os.stat(media_file_path)
    except OSError:
        return None
    return f"{os.path.abspath(str(media_file_path))}|{st.st_size}|{st.st_mtime_ns}"


def _get_media_metadata_cache() -> Dict[str, list]:
    global _media_metadata_cache
    if _media_metadata_cache is None:
        try:
            with open(_MEDIA_METADATA_CACHE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            _media_metadata_cache = data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            _media_metadata_cache = {}
    return _media_metadata_cache


def flush_media_metadata_cache() -> None:
    """Persist newly probed video metadata (no-op when nothing changed)."""
    global _media_metadata_cache_dirty
    with _media_metadata_cache_lock:
        if not _media_metadata_cache_dirty or _media_metadata_cache is None:
            return
        try:
            os.makedirs(os.path.dirname(_MEDIA_METADATA_CACHE_PATH), exist_ok=True)
            tmp_path = _MEDIA_METADATA_CACHE_PATH + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(_media_metadata_cache, f)
            os.replace(tmp_path, _MEDIA_METADATA_CACHE_PATH)
            _media_metadata_cache_dirty = False
        except OSError as e:
            print(f"[WARN] Could not save media metadata cache: {e}")


def probe_media_metadata(media_file_path, file_type) -> Optional[MediaMetadata]:
    global _media_metadata_cache_dirty
    if file_type == "video":
        cache_key = _media_metadata_cache_key(media_file_path)
        if cache_key is not None:
            with _media_metadata_cache_lock:
                cached = _get_media_metadata_cache().get(cache_key)
            if isinstance(cached, list) and len(cached) == 5:
                try:
                    return MediaMetadata(
                        width=int(cached[0]),
                        height=int(cached[1]),
                        total_frames=int(cached[2]),
                        frame_rate=float(cached[3]),
                        bitrate_kbits=float(cached[4]),
                    )
                except (TypeError, ValueError):
                    pass
        metadata = _probe_media_metadata_uncached(media_file_path, file_type)
        if metadata is not None and cache_key is not None:
            with _media_metadata_cache_lock:
                _get_media_metadata_cache()[cache_key] = [
                    metadata.width,
                    metadata.height,
                    metadata.total_frames,
                    metadata.frame_rate,
                    metadata.bitrate_kbits,
                ]
                _media_metadata_cache_dirty = True
        return metadata
    return _probe_media_metadata_uncached(media_file_path, file_type)


def _probe_media_metadata_uncached(
    media_file_path, file_type
) -> Optional[MediaMetadata]:
    """Read dimensions/length of a media file without decoding its pixels.

    Images are read header-only via PIL and videos through OpenCV properties.
    Returns None for webcams/screen and for anything that cannot be probed.
    """
    if file_type == "image":
        try:
            with Image.open(media_file_path) as img:
                width, height = img.size
        except Exception as e:
            print(f"[WARN] Could not read image metadata for {media_file_path}: {e}")
            return None
        return MediaMetadata(width=int(width), height=int(height), total_frames=1)

    if file_type != "video":
        return None

    cap = None
    try:
        cap = cv2.VideoCapture(str(media_file_path))
        if not cap.isOpened():
            return None
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_rate = float(cap.get(cv2.CAP_PROP_FPS))
        bitrate_kbits = float(cap.get(cv2.CAP_PROP_BITRATE))
    except Exception as e:
        print(f"[WARN] Could not read video metadata for {media_file_path}: {e}")
        return None
    finally:
        if cap is not None:
            cap.release()

    if get_video_rotation(str(media_file_path)) in (90, 270):
        width, height = height, width

    return MediaMetadata(
        width=max(0, width),
        height=max(0, height),
        total_frames=max(0, total_frames),
        frame_rate=max(0.0, frame_rate),
        bitrate_kbits=max(0.0, bitrate_kbits),
    )


def target_media_path_sort_key(
    media_path: str,
    mode: str,
    metadata: Optional[MediaMetadata] = None,
) -> tuple:
    """Sort key for filesystem media paths (name/date/size/dims/pixels/frames)."""
    path_lower = media_path.lower()
    if mode == "date":
        try:
            return (0, os.path.getmtime(media_path), path_lower)
        except OSError:
            return (0, 0.0, path_lower)
    if mode == "size":
        try:
            return (0, os.path.getsize(media_path), path_lower)
        except OSError:
            return (0, 0, path_lower)
    if mode in ("dimensions", "pixels", "frames"):
        meta = metadata
        if meta is None:
            meta = probe_media_metadata(media_path, get_file_type(media_path))
        if meta is None:
            return (1, 0, path_lower)
        if mode == "dimensions":
            # Width first, then height, then name — matches PR #267 ordering idea.
            return (0, int(meta.width), int(meta.height), path_lower)
        if mode == "pixels":
            return (0, int(meta.pixels), path_lower)
        return (0, int(meta.total_frames), path_lower)
    return (0, os.path.basename(media_path).lower())


def format_target_media_tooltip(
    media_path: str,
    file_type: str | None = None,
    metadata: Optional[MediaMetadata] = None,
    *,
    file_mtime: float | None = None,
    file_size: int | None = None,
) -> str:
    """Build a rich tooltip for a target-media card."""
    lines = [os.path.basename(media_path) or str(media_path)]
    if file_type:
        lines.append(f"Type: {file_type}")
    if file_mtime:
        try:
            lines.append(
                f"Date: {datetime.fromtimestamp(float(file_mtime)).strftime('%Y-%m-%d %H:%M:%S')}"
            )
        except (OSError, OverflowError, ValueError):
            pass
    if file_size is not None and int(file_size) > 0:
        size = float(file_size)
        units = ("B", "KB", "MB", "GB")
        unit_idx = 0
        while size >= 1024.0 and unit_idx < len(units) - 1:
            size /= 1024.0
            unit_idx += 1
        lines.append(f"Size: {size:.1f} {units[unit_idx]}")
    lines.append(f"Path: {media_path}")
    if metadata is not None:
        if metadata.width > 0 and metadata.height > 0:
            lines.append(f"Dimensions: {metadata.width}×{metadata.height}")
            lines.append(f"Pixels: {metadata.pixels:,}")
        if metadata.total_frames > 0:
            lines.append(f"Frames: {metadata.total_frames}")
        if metadata.frame_rate > 0:
            lines.append(f"FPS: {metadata.frame_rate:.2f}")
        if metadata.bitrate_kbits > 0:
            lines.append(f"Bitrate: {metadata.bitrate_kbits:.0f} kbps")
    return "\n".join(lines)


def refresh_target_media_file_stats(button) -> None:
    """Read file mtime/size once for target media cards used in list sorting."""
    if getattr(button, "is_webcam", False) or getattr(button, "is_screen_capture", False):
        button._file_mtime = 0.0
        button._file_size = 0
        button._file_stats_loaded = True
        return

    path = str(getattr(button, "media_path", ""))
    try:
        button._file_mtime = os.path.getmtime(path)
        button._file_size = os.path.getsize(path)
    except OSError:
        button._file_mtime = 0.0
        button._file_size = 0
    button._file_stats_loaded = True

    metadata = getattr(button, "_media_metadata", None)
    if hasattr(button, "setToolTip"):
        button.setToolTip(
            format_target_media_tooltip(
                path,
                getattr(button, "file_type", None),
                metadata,
                file_mtime=getattr(button, "_file_mtime", None),
                file_size=getattr(button, "_file_size", None),
            )
        )


def get_scaled_resolution(
    media_width: Optional[int] = None,
    media_height: Optional[int] = None,
    max_width: Optional[int] = None,
    max_height: Optional[int] = None,
    media_capture: Optional[cv2.VideoCapture] = None,
) -> tuple[int, int]:
    """
    Calculates scaled dimensions for media to fit within given bounds while maintaining aspect ratio.

    This function can determine the source dimensions in two ways:
    1. Directly from the `media_width` and `media_height` arguments.
    2. By extracting them from a `cv2.VideoCapture` object if the dimensions are not provided.

    If the original dimensions are larger than the bounds (`max_width`, `max_height`),
    it scales them down proportionally.

    Args:
        media_width (int, optional): The original width of the media. Defaults to None.
        media_height (int, optional): The original height of the media. Defaults to None.
        max_width (int, optional): The maximum allowed width. Defaults to 1920.
        max_height (int, optional): The maximum allowed height. Defaults to 1080.
        media_capture (cv2.VideoCapture, optional): A video capture object to get dimensions from if they are not provided. Defaults to None.

    Returns:
        tuple[int, int]: A tuple containing the new scaled (width, height).
    """
    # Set default maximum bounds if not provided.
    if max_width is None:
        max_width = 1920
    if max_height is None:
        max_height = 1080

    # If dimensions are not provided, try to get them from the video capture object.
    if (
        (media_width is None or media_height is None)
        and media_capture
        and media_capture.isOpened()
    ):
        media_width = media_capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        media_height = media_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)

    # If dimensions are still not available, we cannot proceed.
    if (
        media_width is None
        or media_height is None
        or media_width == 0
        or media_height == 0
    ):
        return 0, 0  # Return a zero size if dimensions are invalid.

    # Check if the media dimensions exceed the maximum bounds.
    if media_width > max_width or media_height > max_height:
        # Calculate the scaling ratio for width and height.
        width_scale = max_width / media_width
        height_scale = max_height / media_height

        # Use the smaller ratio to ensure the media fits entirely within the bounds.
        scale = min(width_scale, height_scale)

        # Apply the scaling factor to the dimensions.
        scaled_width = media_width * scale
        scaled_height = media_height * scale

        return max(1, int(scaled_width)), max(1, int(scaled_height))

    # If the media is already within bounds, return its original dimensions.
    return max(1, int(media_width)), max(1, int(media_height))


def get_video_rotation(media_path: str) -> int:
    """
    Uses ffprobe to retrieve the video rotation metadata using a recursive search strategy.
    This is robust against variations in JSON structure (tags vs side_data_list).
    Returns 0, 90, 180, or 270.
    """

    # If OpenCV (>= 4.8.0) supports auto-rotation, we let it handle the rotation natively.
    # Returning 0 bypasses the slow ffprobe subprocess entirely, which massively
    # speeds up directory scanning and thumbnail generation!
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        return 0

    print(
        f"[INFO] Checking video rotation metadata for: {os.path.basename(media_path)}..."
    )

    if not is_ffmpeg_in_path():
        return 0

    try:
        # We select only the first video stream (v:0) to avoid getting audio rotation metadata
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

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        stdout_data, stderr_data = process.communicate(timeout=10)

        if process.returncode != 0:
            print(f"[ERROR] ffprobe failed. Error: {stderr_data}")
            return 0

        data = json.loads(stdout_data)

        # --- Helper: Recursive Search ---
        def find_rotation_value(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k.lower() == "rotation":
                        return v
                    # Recursive call for nested dicts
                    result = find_rotation_value(v)
                    if result is not None:
                        return result
            elif isinstance(obj, list):
                for item in obj:
                    # Recursive call for items in lists
                    result = find_rotation_value(item)
                    if result is not None:
                        return result
            return None

        # Search for 'rotation' anywhere in the JSON
        rotation_raw = find_rotation_value(data)

        if rotation_raw is not None:
            try:
                rotation_angle = int(float(rotation_raw))

                # Normalize angle
                if rotation_angle < 0:
                    rotation_angle += 360
                rotation_angle = rotation_angle % 360

                # Align to standard angles
                if 85 <= rotation_angle <= 95:
                    print("[INFO] Detected video rotation: 90°")
                    return 90
                elif 175 <= rotation_angle <= 185:
                    print("[INFO] Detected video rotation: 180°")
                    return 180
                elif 265 <= rotation_angle <= 275:
                    print("[INFO] Detected video rotation: 270°")
                    return 270
                elif rotation_angle != 0:
                    print(
                        f"[INFO] Found rotation '{rotation_angle}°', but ignoring non-standard angle."
                    )

            except (ValueError, TypeError):
                pass  # Found the key but value wasn't a number

    except Exception as e:
        print(f"[ERROR] Video rotation check failed: {e}")

    print("[INFO] No rotation metadata applied (returning 0).")
    return 0


_START_TIMES_CACHE_MAX = 64
_start_times_cache: dict[tuple[str, int, int], tuple[float, float]] = {}


def probe_video_start_times(media_path: str) -> tuple[float, float] | None:
    """When the first video frame and the whole file start, in seconds.

    None when ffprobe cannot tell. Both are 0 in most files, but not in many .ts
    recordings, nor when the picture starts later than the sound.
    """
    try:
        stat = os.stat(media_path)
    except OSError:
        return None
    key = (str(media_path), stat.st_mtime_ns, stat.st_size)
    known = _start_times_cache.get(key)
    if known is not None:
        return known

    popen_kw: Dict[str, Any] = {}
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
                "stream=start_time:format=start_time",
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
        data = json.loads(result.stdout)
        file_start = float(data["format"].get("start_time") or 0.0)
        video_start = float(data["streams"][0].get("start_time") or file_start)
    except (OSError, subprocess.SubprocessError, ValueError, LookupError, TypeError):
        return None
    while len(_start_times_cache) >= _START_TIMES_CACHE_MAX:
        _start_times_cache.pop(next(iter(_start_times_cache)))
    _start_times_cache[key] = (video_start, file_start)
    return video_start, file_start


def _apply_frame_rotation(frame: np.ndarray, angle: int) -> np.ndarray:
    """Applies OpenCV rotation to a frame based on a metadata angle."""
    # The 'rotation: 90' tag typically implies a counter-clockwise rotation
    # to turn landscape (1920x1080) into portrait (1080x1920).
    if angle == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif angle == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    return frame


def check_and_warn_vfr(file_path: str) -> bool:
    """
    Samples the first 200 frames using ffprobe to accurately detect Variable Frame Rate (VFR).
    Headers are often inaccurate, so analyzing actual packet durations is the safest method.

    Args:
        file_path (str): The absolute path to the video file.

    Returns:
        bool: True if VFR is detected, False otherwise.
    """
    if not file_path or not os.path.isfile(file_path):
        return False

    try:
        # We read the packet duration of the first 200 frames.
        # This is virtually instantaneous as it only reads container metadata, not pixel data.
        args = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pkt_duration_time",
            "-read_intervals",
            "%+#200",  # Read only the first 200 frames
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            file_path,
        ]
        result = subprocess.run(args, capture_output=True, text=True, timeout=10)

        if result.returncode != 0:
            return False

        durations = set()
        for line in result.stdout.strip().split("\n"):
            line = line.strip()
            if line and line != "N/A":
                try:
                    # Round to 3 decimal places to ignore floating point inaccuracies
                    durations.add(round(float(line), 3))
                except ValueError:
                    pass

        # If we have more than one distinct frame duration, the video is Variable Frame Rate.
        is_vfr = len(durations) > 1

        if is_vfr:
            print(
                "[WARN] -------------------------------------------------------------"
            )
            print("[WARN] VARIABLE FRAME RATE (VFR) DETECTED IN SOURCE VIDEO!")
            print("[WARN] The original media does not maintain a constant framerate.")
            print(
                "[WARN] Audio sync drift may occur during long recordings. For flawless"
            )
            print("[WARN] results, please transcode your video to Constant Frame Rate")
            print("[WARN] (CFR) using a tool like Handbrake before processing it here.")
            print(
                "[WARN] -------------------------------------------------------------"
            )
        else:
            print(
                "[INFO] Video framerate is Constant (CFR). Audio sync should be perfect."
            )

        return is_vfr

    except Exception as e:
        print(f"[WARN] Could not probe VFR status for {file_path}: {e}")
        return False


def benchmark(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()  # Record the start time
        result = func(*args, **kwargs)  # Call the original function
        end_time = time.perf_counter()  # Record the end time
        elapsed_time = end_time - start_time  # Calculate elapsed time
        print(
            f"[INFO] Function '{func.__name__}' executed in {elapsed_time:.6f} seconds."
        )
        return result  # Return the result of the original function

    return wrapper


# --- OPTIMIZED MULTI-THREADING VIDEO LOCKS ---
_capture_locks: Dict[int, threading.Lock] = {}
_locks_mutex = threading.Lock()


def _get_capture_lock(capture_obj: cv2.VideoCapture) -> threading.Lock:
    """Retrieves or creates a unique thread lock for a specific VideoCapture instance."""
    obj_id = id(capture_obj)
    with _locks_mutex:
        if obj_id not in _capture_locks:
            _capture_locks[obj_id] = threading.Lock()
        return _capture_locks[obj_id]


def hardware_video_decode_preferences(main_window: Any) -> Tuple[bool, Optional[int]]:
    """(prefer_gpu, gpu_id) for NVDEC decoding from the Settings toggle and compute GPU."""
    control = getattr(main_window, "control", None) or {}
    prefer_gpu = bool(control.get("PyNvVideoCodecDecodeToggle", True))
    gpu_id: Optional[int] = None
    models_processor = getattr(main_window, "models_processor", None)
    getter = getattr(models_processor, "get_compute_cuda_device_id", None)
    if callable(getter):
        try:
            gpu_id = int(getter())
        except Exception:
            gpu_id = None
    return prefer_gpu, gpu_id


def open_video_capture(
    media_path: str,
    main_window: Any = None,
    *,
    prefer_gpu: Optional[bool] = None,
    gpu_id: Optional[int] = None,
) -> Any:
    """Open a video file with NVDEC (PyNvVideoCodec) when enabled, else OpenCV.

    The OpenCV fallback has ``CAP_PROP_ORIENTATION_AUTO`` enabled, like the
    callers did before; ``NvVideoCapture`` applies the container rotation itself.
    """
    if main_window is not None:
        mw_prefer, mw_gpu = hardware_video_decode_preferences(main_window)
        if prefer_gpu is None:
            prefer_gpu = mw_prefer
        if gpu_id is None:
            gpu_id = mw_gpu
    from app.processors.video_utils.nv_video_codec import (
        open_video_capture as _open_nv_or_cv,
    )

    capture = _open_nv_or_cv(str(media_path), prefer_gpu=bool(prefer_gpu), gpu_id=gpu_id)
    if main_window is not None:
        if is_gpu_backed_capture(capture):
            print(
                f"[INFO] Video decoding: NVDEC on GPU {getattr(capture, 'gpu_id', '?')} "
                f"({getattr(capture, 'codec_name', '?')}) for {os.path.basename(str(media_path))}"
            )
        else:
            print(
                f"[INFO] Video decoding: OpenCV (CPU) for {os.path.basename(str(media_path))}"
            )
    return capture


def is_gpu_backed_capture(capture_obj: Any) -> bool:
    return bool(getattr(capture_obj, "is_gpu_backed", False))


def capture_get_prop(capture_obj: cv2.VideoCapture, prop_id: int) -> float:
    """
    Thread-safe ``VideoCapture.get`` for captures shared across threads.

    Unsynchronized ``get`` while another thread holds the decoder (e.g. inside
    ``read()``) can trigger libavcodec threaded-decode assertions such as
    ``fctx->async_lock`` on some builds/backends.
    """
    capture_lock = _get_capture_lock(capture_obj)
    with capture_lock:
        return capture_obj.get(prop_id)


def skip_frames(capture_obj: Any, count: int) -> int:
    """Advance ``count`` frames without converting them; returns how many were passed."""
    with _get_capture_lock(capture_obj):
        if is_gpu_backed_capture(capture_obj):
            return capture_obj.skip(count)
        done = 0
        while done < count and capture_obj.grab():
            done += 1
        return done


def read_frame(
    capture_obj: cv2.VideoCapture,
    media_rotation: int = 0,
    preview_target_height: Optional[int] = None,
    *,
    seek_to_frame_first: Optional[int] = None,
    seek_msec_keypoint: bool = False,
    seek_keypoint_fps: float = 0.0,
    upscaler: Optional[Callable[[np.ndarray, int, int], np.ndarray]] = None,
    keep_on_gpu: bool = False,
) -> Tuple[bool, Any]:
    """
    Reads a single frame from the video capture object in a thread-safe manner,
    applies rotation, and dynamically scales the image if necessary.

    The 'lock' (Point 5) is critical as 'capture_obj' is a shared resource.
    It prevents race conditions between the feeder thread and seek operations.

    When ``seek_to_frame_first`` is set, seek and ``read()`` run under the *same*
    lock acquisition. A separate ``seek_frame`` + ``read_frame`` pair can let
    another thread use the capture between seek and read and corrupt libavcodec
    threaded decode (e.g. ``fctx->async_lock`` assertion).

    ``upscaler(frame_bgr, width, height)`` replaces the default interpolation when
    the source is smaller than ``preview_target_height``.

    Returns a BGR array, or a ``GpuFrame`` when ``keep_on_gpu`` is set and the frame
    was decoded on the GPU and needs nothing else on the CPU.

    Set ``VISIOMASTER_PERF_READ_FRAME_DETAIL=1`` for a per-call line:
    ``cap_read_ms`` (OpenCV decode/read), ``rotate_ms``, ``resize_ms``.
    """
    _read_detail = os.environ.get(
        "VISIOMASTER_PERF_READ_FRAME_DETAIL", ""
    ).strip().lower() in ("1", "true", "yes", "on")
    _cap_ms = _rot_ms = _rsz_ms = 0.0

    capture_lock = _get_capture_lock(capture_obj)
    gpu_frame_done = False
    already_rotated = False

    if _read_detail:
        _t_cap0 = time.perf_counter()
    with capture_lock:
        if isinstance(capture_obj, ScreenCaptureSource):
            ret, frame = capture_obj.read()
        elif is_gpu_backed_capture(capture_obj):
            # NVDEC: frame-accurate seeks are cheap, so keypoint (msec) seeks are
            # unnecessary; rotate/resize happen in VRAM before one BGR download.
            if seek_to_frame_first is not None:
                capture_obj.set(cv2.CAP_PROP_POS_FRAMES, int(seek_to_frame_first))
            ret, tensor_chw = capture_obj.read_gpu(
                rotation=media_rotation,
                target_height=preview_target_height if upscaler is None else None,
            )
            frame = None
            if ret and tensor_chw is not None:
                already_rotated = True
                # Left to the resize step below when the upscaler has to do it.
                gpu_frame_done = (
                    upscaler is None
                    or preview_target_height is None
                    or tensor_chw.shape[1] >= preview_target_height
                )
                if upscaler is not None and gpu_frame_done and preview_target_height:
                    from app.processors.video_utils.nv_video_codec import resize_gpu_chw

                    # Through GpuFrame, or the decoder could write the next frame in
                    # this memory before the resize has read it.
                    tensor_chw = resize_gpu_chw(
                        GpuFrame(tensor_chw).tensor(), int(preview_target_height)
                    )
                if keep_on_gpu and gpu_frame_done:
                    return True, GpuFrame(tensor_chw)
                frame = (
                    tensor_chw[[2, 1, 0]].permute(1, 2, 0).contiguous().cpu().numpy()
                )
            del tensor_chw
        else:
            if seek_to_frame_first is not None:
                fn = int(seek_to_frame_first)
                if seek_msec_keypoint:
                    try:
                        f = float(seek_keypoint_fps)
                    except (TypeError, ValueError):
                        f = 0.0
                    if f > 0.25:
                        msec = max(0.0, (float(fn) / f) * 1000.0)
                        if not capture_obj.set(cv2.CAP_PROP_POS_MSEC, msec):
                            capture_obj.set(cv2.CAP_PROP_POS_FRAMES, fn)
                    else:
                        capture_obj.set(cv2.CAP_PROP_POS_FRAMES, fn)
                else:
                    capture_obj.set(cv2.CAP_PROP_POS_FRAMES, fn)
            ret, frame = capture_obj.read()
    if _read_detail:
        _cap_ms = (time.perf_counter() - _t_cap0) * 1000.0

    # OpenCV can return ret=True but None at end-of-stream
    if not ret or frame is None:
        return False, None
    if gpu_frame_done:
        return True, frame

    # 1. Apply rotation (if necessary)
    if media_rotation != 0 and not already_rotated:
        if _read_detail:
            _t_rot0 = time.perf_counter()
        frame = _apply_frame_rotation(frame, media_rotation)
        if _read_detail:
            _rot_ms = (time.perf_counter() - _t_rot0) * 1000.0

    # 2. Apply resizing (if necessary)
    # Done *after* the lock to avoid holding it during CPU-intensive resizing.
    if preview_target_height is not None:
        try:
            original_height, original_width = frame.shape[:2]
            if original_height == 0:
                return True, frame  # Avoid division by zero

            target_height = preview_target_height

            if target_height != original_height:
                aspect_ratio = original_width / original_height
                target_width = int(target_height * aspect_ratio)

                if target_width % 2 != 0:
                    target_width += 1

                if target_height > original_height:
                    inter_method = cv2.INTER_LANCZOS4
                else:
                    inter_method = cv2.INTER_AREA

                if _read_detail:
                    _t_rsz0 = time.perf_counter()
                if upscaler is not None and target_height > original_height:
                    frame = upscaler(frame, target_width, target_height)
                else:
                    frame = cv2.resize(
                        frame, (target_width, target_height), interpolation=inter_method
                    )
                if _read_detail:
                    _rsz_ms = (time.perf_counter() - _t_rsz0) * 1000.0
        except Exception as e:
            print(f"[ERROR] Failed to resize frame in preview_mode: {e}")
            return True, frame

    if _read_detail:
        print(
            f"[PERF-READ-FRAME] cap_read_ms={_cap_ms:.2f} rotate_ms={_rot_ms:.2f} "
            f"resize_ms={_rsz_ms:.2f}",
            flush=True,
        )

    if frame is not None and not frame.flags["C_CONTIGUOUS"]:
        frame = np.ascontiguousarray(frame)
    return True, frame


# OpenCV-reported FOURCC tags for AV1 in MP4/MKV (used for lighter scrub heuristics).
AV1_FOURCC_TAGS = frozenset({"av01", "dav1"})


def is_av1_fourcc_tag(tag: str) -> bool:
    """True if *tag* (from :func:`cv_fourcc_to_tag`) names an AV1 bitstream."""
    t = (tag or "").strip().lower().rstrip("\x00")
    return t in AV1_FOURCC_TAGS


def seek_frame(capture_obj: cv2.VideoCapture, frame_number: int) -> bool:
    """
    Seeks a video capture object to a specific frame number in a thread-safe manner.
    Uses the same global lock as read_frame to prevent deadlocks.

    Args:
        capture_obj (cv2.VideoCapture): The shared OpenCV capture object.
        frame_number (int): The frame number to seek to.

    Returns:
        bool: The result of capture_obj.set().
    """
    if isinstance(capture_obj, ScreenCaptureSource):
        return True
    capture_lock = _get_capture_lock(capture_obj)
    with capture_lock:
        return capture_obj.set(cv2.CAP_PROP_POS_FRAMES, frame_number)


def seek_frame_fast_keypoint(
    capture_obj: cv2.VideoCapture, frame_number: int, fps: float
) -> bool:
    """
    Seek using presentation timestamp (milliseconds) when FPS is known.

    Intended for AV1 scrub previews: the demuxer often snaps to a nearby sync
    point, which is faster than strict frame-index seeks but not frame-accurate.
    Falls back to :func:`seek_frame` if FPS is unusable or ``POS_MSEC`` fails.
    """
    if isinstance(capture_obj, ScreenCaptureSource):
        return True
    capture_lock = _get_capture_lock(capture_obj)
    try:
        f = float(fps)
    except (TypeError, ValueError):
        f = 0.0
    with capture_lock:
        if f > 0.25:
            msec = max(0.0, (float(frame_number) / f) * 1000.0)
            if capture_obj.set(cv2.CAP_PROP_POS_MSEC, msec):
                return True
        return capture_obj.set(cv2.CAP_PROP_POS_FRAMES, frame_number)


def release_capture(capture_obj: cv2.VideoCapture):
    """
    Releases the OpenCV capture object in a thread-safe manner.
    Uses the same global lock as read_frame to prevent deadlocks.
    """
    if capture_obj is None:
        return

    obj_id = id(capture_obj)
    capture_lock = _get_capture_lock(capture_obj)

    with capture_lock:
        if isinstance(capture_obj, ScreenCaptureSource):
            capture_obj.release()
        elif capture_obj.isOpened():
            capture_obj.release()

    with _locks_mutex:
        _capture_locks.pop(obj_id, None)


def read_image_file(image_path):
    try:
        img_array = np.fromfile(image_path, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)  # Always load as BGR
    except Exception as e:
        print(f"[ERROR] Failed to load {image_path}: {e}")
        return None

    if img is None:
        print("[ERROR] Failed to decode:", image_path)
        return None

    return img  # Return BGR format


def get_output_file_path(
    original_media_path: str,
    output_folder: str,
    media_type: str = "video",
    job_name: Optional[str] = None,
    use_job_name_for_output: bool = False,
    output_file_name: Optional[str] = None,
) -> str:
    """
    Determines the full output path for a processed media file based on a priority system.

    The base name for the output file is determined by the following priorities:
    1. `output_file_name`: If provided and `use_job_name_for_output` is False.
    2. `job_name`: If provided and `use_job_name_for_output` is True.
    3. Fallback: A combination of the original filename and a current timestamp.

    The file extension is determined by the `media_type`.

    Args:
        original_media_path (str): The path of the original input media.
        output_folder (str): The directory where the output file will be saved.
        media_type (str): The type of media ('video' or 'image'), used to determine the extension.
        job_name (str, optional): The name of the current job, used if `use_job_name_for_output` is True.
        use_job_name_for_output (bool): Flag to indicate if the job name should be used for the output filename.
        output_file_name (str, optional): A specific name for the output file.

    Returns:
        str: The fully constructed, absolute path for the output file.
    """
    date_and_time = datetime.now().strftime(r"%Y_%m_%d_%H_%M_%S")
    input_filename = os.path.basename(original_media_path)
    temp_path = Path(input_filename)

    output_base_name = None

    # --- Filename Priority Logic ---
    # Priority 1: Use the specific `output_file_name` if provided and not overridden by the job name flag.
    if not use_job_name_for_output and output_file_name:
        output_base_name = output_file_name
    # Priority 2: Use the `job_name` if the corresponding flag is checked.
    elif use_job_name_for_output and job_name:
        output_base_name = job_name
    # Priority 3 (Fallback): Use the original filename with a timestamp to ensure uniqueness.
    else:
        output_base_name = f"{temp_path.stem}_{date_and_time}"

    # --- Extension Logic ---
    if media_type == "video":
        extension = ".mp4"
    elif media_type == "image":
        extension = ".png"  # Default to PNG for processed images.
    elif media_type == "jpegimage":
        extension = ".jpg"  # Default to PNG for processed images.
    else:
        # If media type is unknown, try to preserve the original extension or default to nothing.
        extension = temp_path.suffix if temp_path.suffix else ""

    # --- Final Path Construction ---
    output_filename = f"{output_base_name}{extension}"
    output_file_path = os.path.join(output_folder, output_filename)
    return output_file_path


def is_ffmpeg_in_path():
    if not cmd_exist("ffmpeg"):
        print("[ERROR] FFMPEG Not found in your system!")
        return False
    return True


def read_video_frame_ffmpeg_input_seek(
    media_path: str,
    frame_index: int,
    fps: float,
    *,
    max_height: int = 480,
    timeout_sec: float = 14.0,
) -> Tuple[bool, Optional[np.ndarray]]:
    """
    Decode a single preview frame using FFmpeg with *input* seeking (-ss before -i).

    This skips most demux/decode work before the seek point (much faster than
    OpenCV frame-index seek on AV1), but timing is only as accurate as
    ``frame_index / fps`` and keyframe spacing.

    Returns BGR uint8 image or (False, None) on failure.
    """
    if not media_path or not cmd_exist("ffmpeg"):
        return False, None
    try:
        f = float(fps)
    except (TypeError, ValueError):
        f = 0.0
    eff_fps = f if f > 0.25 else 30.0
    sec = max(0.0, float(frame_index) / eff_fps)
    mh = max(64, min(int(max_height), 2160))

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-ss",
        f"{sec:.6f}",
        "-i",
        os.path.normpath(str(media_path)),
        "-an",
        "-map",
        "0:v:0",
        "-frames:v",
        "1",
        "-vf",
        f"scale=-2:{mh}:flags=fast_bilinear",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-q:v",
        "8",
        "-",
    ]
    popen_kw: Dict[str, Any] = {}
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        popen_kw["creationflags"] = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
            **popen_kw,
        )
    except subprocess.TimeoutExpired:
        return False, None
    except OSError:
        return False, None

    if proc.returncode != 0 or not proc.stdout:
        return False, None

    buf = np.frombuffer(proc.stdout, dtype=np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if frame is None:
        return False, None
    return True, frame


def cmd_exist(cmd):
    try:
        return shutil.which(cmd) is not None
    except ImportError:
        return any(
            os.access(os.path.join(path, cmd), os.X_OK)
            for path in os.environ["PATH"].split(os.pathsep)
        )


def get_dir_of_file(file_path):
    if file_path:
        return os.path.dirname(file_path)
    return os.path.curdir


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """
    Converts a PyTorch tensor to a PIL Image.
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    if tensor.dim() == 3 and tensor.shape[0] == 1:
        tensor = tensor.repeat(3, 1, 1)
    if tensor.dtype == torch.float32 or tensor.dtype == torch.float64:
        tensor = (tensor * 255).clamp(0, 255).byte()
    tensor = tensor.permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(tensor)


def keypoints_adjustments(
    kps_5: np.ndarray,
    parameters: Mapping[str, Any],
    source_kps: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Adjusts facial keypoints for morphing and manual alignments.
    Uses a Local Anisotropic Alignment strategy. This separates horizontal (Yaw)
    and vertical (Pitch) perspective compression by flat-rotating the face,
    scaling axes independently, and rotating back. It perfectly preserves
    inter-ocular distance while allowing jaw compression.
    """
    kps_5_adj = kps_5.copy()

    if (
        parameters.get("FaceKeypointsReplaceEnableToggle", False)
        and source_kps is not None
    ):
        morph_amount = parameters.get("FaceKeypointsReplaceDecimalSlider", 0.0)

        if morph_amount > 0.0:
            try:
                # 1. Isolate Translation: Center the keypoints
                tgt_centroid = np.mean(kps_5_adj, axis=0)
                src_centroid = np.mean(source_kps, axis=0)

                tgt_centered = kps_5_adj - tgt_centroid
                src_centered = source_kps - src_centroid

                # 2. Find Roll Angles based strictly on the eyes (Indices 0 and 1)
                # This gives us the true intrinsic tilt axis of the face
                angle_tgt = np.arctan2(
                    kps_5_adj[1, 1] - kps_5_adj[0, 1], kps_5_adj[1, 0] - kps_5_adj[0, 0]
                )
                angle_src = np.arctan2(
                    source_kps[1, 1] - source_kps[0, 1],
                    source_kps[1, 0] - source_kps[0, 0],
                )

                # 3. Rotate both faces to be perfectly upright/horizontal (Roll = 0)
                cos_tgt, sin_tgt = np.cos(-angle_tgt), np.sin(-angle_tgt)
                R_flat_tgt = np.array([[cos_tgt, -sin_tgt], [sin_tgt, cos_tgt]])
                tgt_flat = tgt_centered @ R_flat_tgt.T

                cos_src, sin_src = np.cos(-angle_src), np.sin(-angle_src)
                R_flat_src = np.array([[cos_src, -sin_src], [sin_src, cos_src]])
                src_flat = src_centered @ R_flat_src.T

                # 4. Local Anisotropic Scale (Independent X and Y)
                # X std-dev is primarily dictated by eye distance (Width).
                # Y std-dev is primarily dictated by eye-to-mouth distance (Height).
                eps = 1e-6
                std_tgt = np.std(tgt_flat, axis=0) + eps
                std_src = np.std(src_flat, axis=0) + eps

                scale_x = std_tgt[0] / std_src[0]
                scale_y = std_tgt[1] / std_src[1]

                # 5. Apply Independent Scaling
                # If target looks down -> scale_y compresses, scale_x is kept intact!
                src_flat_scaled = src_flat * np.array([scale_x, scale_y])

                # 6. Rotate back to the Target's original Roll angle
                cos_inv, sin_inv = np.cos(angle_tgt), np.sin(angle_tgt)
                R_unflat = np.array([[cos_inv, -sin_inv], [sin_inv, cos_inv]])

                src_aligned = src_flat_scaled @ R_unflat.T

                # 7. Final translation
                source_kps_aligned = src_aligned + tgt_centroid

                # 8. Apply linear interpolation (Morphing)
                kps_5_adj = (
                    kps_5_adj + morph_amount * (source_kps_aligned - kps_5_adj)
                ).astype(np.float32)

            except Exception as e:
                print(f"[WARNING] Face Keypoints Morphing bypassed: {e}")

    # --- MANUAL ALIGNMENTS (Sliders) ---
    if parameters.get("FaceAdjEnableToggle", False):
        kps_5_adj[:, 0] += parameters["KpsXSlider"]
        kps_5_adj[:, 1] += parameters["KpsYSlider"]
        kps_5_adj[:, 0] -= 255
        kps_5_adj[:, 0] *= 1 + parameters["KpsScaleSlider"] / 100.0
        kps_5_adj[:, 0] += 255
        kps_5_adj[:, 1] -= 255
        kps_5_adj[:, 1] *= 1 + parameters["KpsScaleSlider"] / 100.0
        kps_5_adj[:, 1] += 255

    if (
        parameters.get("LandmarksPositionAdjEnableToggle", False)
        and kps_5_adj.shape[0] >= 5
    ):
        kps_5_adj[0][0] += parameters["EyeLeftXAmountSlider"]
        kps_5_adj[0][1] += parameters["EyeLeftYAmountSlider"]
        kps_5_adj[1][0] += parameters["EyeRightXAmountSlider"]
        kps_5_adj[1][1] += parameters["EyeRightYAmountSlider"]
        kps_5_adj[2][0] += parameters["NoseXAmountSlider"]
        kps_5_adj[2][1] += parameters["NoseYAmountSlider"]
        kps_5_adj[3][0] += parameters["MouthLeftXAmountSlider"]
        kps_5_adj[3][1] += parameters["MouthLeftYAmountSlider"]
        kps_5_adj[4][0] += parameters["MouthRightXAmountSlider"]
        kps_5_adj[4][1] += parameters["MouthRightYAmountSlider"]

    return kps_5_adj


# Bounded LRU cache for static target grids to prevent unbounded VRAM growth over long sessions.
_STATIC_GRID_CACHE_MAX = 16
_static_grid_cache: OrderedDict[
    Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = OrderedDict()
_static_grid_cache_lock = threading.Lock()


def clear_static_grid_cache() -> None:
    """Explicitly releases all cached sampling grid tensors from GPU VRAM."""
    with _static_grid_cache_lock:
        _static_grid_cache.clear()


@torch.no_grad()
def get_grid_for_pasting(
    tform_target_to_source: trans.SimilarityTransform,
    target_h: int,
    target_w: int,
    source_h: int,
    source_w: int,
    device: torch.device,
):
    """
    ULTRA-OPTIMIZED: Generates a sampling grid for grid_sample.
    Uses 1D tensor broadcasting and caches the static target grids in a bounded
    LRU cache to eliminate VRAM memory leaks and allocation overhead per face/frame.
    """
    grid_key = (target_h, target_w, str(device))

    with _static_grid_cache_lock:
        if grid_key in _static_grid_cache:
            _static_grid_cache.move_to_end(grid_key)
            x, y, target_grid_yx_pixels = _static_grid_cache[grid_key]
        else:
            y = torch.arange(target_h, device=device, dtype=torch.float32).view(-1, 1)
            x = torch.arange(target_w, device=device, dtype=torch.float32).view(1, -1)

            grid_y = y.expand(target_h, target_w)
            grid_x = x.expand(target_h, target_w)
            target_grid_yx_pixels = torch.stack((grid_y, grid_x), dim=-1).unsqueeze(0)

            if len(_static_grid_cache) >= _STATIC_GRID_CACHE_MAX:
                _static_grid_cache.popitem(last=False)

            _static_grid_cache[grid_key] = (x, y, target_grid_yx_pixels)

    # Transformation matrix from tform_target_to_source (2x3)
    M = torch.tensor(
        tform_target_to_source.params[0:2, :], dtype=torch.float32, device=device
    )

    # Apply affine transformation using automatic broadcasting -> results in (H, W)
    src_x = x * M[0, 0] + y * M[0, 1] + M[0, 2]
    src_y = x * M[1, 0] + y * M[1, 1] + M[1, 2]

    # Normalize source coordinates directly for grid_sample [-1, 1]
    src_x_norm = (src_x / (source_w - 1.0)) * 2.0 - 1.0
    src_y_norm = (src_y / (source_h - 1.0)) * 2.0 - 1.0

    # Stack to create the final normalized grid: 1 x H x W x 2
    source_grid_normalized_xy = torch.stack((src_x_norm, src_y_norm), dim=-1).unsqueeze(
        0
    )

    return target_grid_yx_pixels, source_grid_normalized_xy


def draw_bounding_boxes_on_detected_faces(
    img: torch.Tensor, det_faces_data: list, color_rgb: list | None = None
) -> torch.Tensor:
    """
    OPTIMIZED: Removed unnecessary .expand() calls.
    Relies on PyTorch's native C++ broadcasting for instant assignment.
    """
    _color = color_rgb if color_rgb is not None else [0, 255, 0]
    for i, fface in enumerate(det_faces_data):
        bbox = fface["bbox"]
        x_min, y_min, x_max, y_max = map(int, bbox)

        # Ensure bounding box is within the image dimensions
        _, h, w = img.shape
        x_min, y_min = max(0, x_min), max(0, y_min)
        x_max, y_max = min(w - 1, x_max), min(h - 1, y_max)

        # Dynamically compute thickness based on the image resolution
        max_dimension = max(img.shape[1], img.shape[2])
        thickness = max(4, max_dimension // 400)

        color_tensor_c11 = torch.tensor(
            _color, dtype=img.dtype, device=img.device
        ).view(-1, 1, 1)

        # PyTorch handles the broadcasting automatically, no need to expand()
        img[:, y_min : y_min + thickness, x_min : x_max + 1] = color_tensor_c11
        img[:, y_max - thickness + 1 : y_max + 1, x_min : x_max + 1] = color_tensor_c11
        img[:, y_min : y_max + 1, x_min : x_min + thickness] = color_tensor_c11
        img[:, y_min : y_max + 1, x_max - thickness + 1 : x_max + 1] = color_tensor_c11

    return img


def draw_head_yaw_ring_on_faces(
    img: torch.Tensor,
    det_faces_data: list,
    color_rgb: list | None = None,
) -> torch.Tensor:
    """
    Draw a YawNet head-orientation ring per face.

    img is (C, H, W) uint8 and is modified in place. Faces without a "yawnet_deg" key
    are skipped.

    The needle points the way the head faces: 0 = toward the camera (drawn down),
    90 = right, 180 = away (up), 270 = left. In image axes (x right, y down) that is
    dx = sin(theta), dy = cos(theta).
    """
    _color = color_rgb if color_rgb is not None else [0, 200, 255]
    _, h, w = img.shape
    max_dimension = max(h, w)

    color_tensor = torch.tensor(_color, dtype=img.dtype, device=img.device).view(
        -1, 1, 1
    )

    for fface in det_faces_data:
        deg = fface.get("yawnet_deg")
        if deg is None:
            continue

        bbox = fface.get("bbox")
        if bbox is None:
            continue
        x_min, y_min, x_max, y_max = (float(v) for v in bbox[:4])

        radius = int(
            min(
                max(0.22 * max(x_max - x_min, y_max - y_min), 12.0),
                max_dimension * 0.08,
            )
        )
        thickness = max(1, radius // 8)

        cx = int(round((x_min + x_max) * 0.5))
        cy = int(round(y_min - radius - thickness - 2))
        cx = min(max(cx, radius + thickness), w - radius - thickness - 1)
        cy = min(max(cy, radius + thickness), h - radius - thickness - 1)
        if cx - radius - thickness < 0 or cy - radius - thickness < 0:
            continue

        lo_y, hi_y = cy - radius - thickness, cy + radius + thickness + 1
        lo_x, hi_x = cx - radius - thickness, cx + radius + thickness + 1
        if hi_y > h or hi_x > w:
            continue

        yy = torch.arange(lo_y, hi_y, device=img.device, dtype=torch.float32) - cy
        xx = torch.arange(lo_x, hi_x, device=img.device, dtype=torch.float32) - cx
        dist = torch.sqrt(yy.view(-1, 1) ** 2 + xx.view(1, -1) ** 2)

        ring = (dist >= radius - thickness) & (dist <= radius + thickness)

        theta = math.radians(float(deg))
        dx, dy = math.sin(theta), math.cos(theta)
        proj = (xx.view(1, -1) * dx + yy.view(-1, 1) * dy).clamp(0.0, float(radius))
        perp = torch.sqrt(
            (xx.view(1, -1) - proj * dx) ** 2 + (yy.view(-1, 1) - proj * dy) ** 2
        )
        needle = perp <= thickness

        mask = (ring | needle).unsqueeze(0)
        region = img[:, lo_y:hi_y, lo_x:hi_x]
        img[:, lo_y:hi_y, lo_x:hi_x] = torch.where(mask, color_tensor, region)

    return img


def paint_landmarks_on_image(img: torch.Tensor, landmarks_data: list) -> torch.Tensor:
    """
    OPTIMIZED: Pre-allocates color tensor to avoid GPU memory overhead in the inner loop.
    NOTE: This function expects the input tensor 'img' to be in (H, W, C) format.
    """
    img_out_hwc = img.clone()
    p = 2

    # Extract dimensions correctly based on (H, W, C) format
    h = img_out_hwc.shape[0]
    w = img_out_hwc.shape[1]

    for item in landmarks_data:
        keypoints = item["kps"]
        kcolor = item["color"]
        if keypoints is not None:
            # Create color tensor once per face (shape: [3]).
            # PyTorch will automatically broadcast this across the [y, x] slice in the (H, W, C) tensor.
            kcolor_tensor = torch.tensor(kcolor, device=img.device, dtype=img.dtype)

            for kpoint in keypoints:
                kx, ky = int(kpoint[0]), int(kpoint[1])

                y_min = max(0, ky - p // 2)
                y_max = min(h, ky + p // 2 + 1)
                x_min = max(0, kx - p // 2)
                x_max = min(w, kx + p // 2 + 1)

                if y_min < y_max and x_min < x_max:
                    img_out_hwc[y_min:y_max, x_min:x_max] = kcolor_tensor

    return img_out_hwc


def cv_fourcc_to_tag(fourcc_val: Any) -> str:
    """Convert OpenCV's FOURCC integer to a readable tag (e.g. 'avc1')."""
    try:
        v = int(round(float(fourcc_val)))
    except (TypeError, ValueError):
        return "—"
    raw = "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))
    tag = raw.rstrip("\x00").strip()
    return tag if tag else "—"


def format_media_duration_hms(total_seconds: Optional[float]) -> str:
    if total_seconds is None:
        return "—"
    try:
        sec = int(round(float(total_seconds)))
    except (TypeError, ValueError, OverflowError):
        return "—"
    if sec < 0:
        return "—"
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _opencv_backend_display_name(api_preference: int) -> str:
    from app.ui.widgets.settings_layout_data import CAMERA_BACKENDS

    for label, val in CAMERA_BACKENDS.items():
        if val == api_preference:
            return label
    return f"API {int(api_preference)}"


def _frame_display_size(frame: Any) -> Optional[Tuple[int, int]]:
    if frame is None:
        return None
    if isinstance(frame, np.ndarray) and frame.ndim >= 2 and frame.size > 0:
        h, w = int(frame.shape[0]), int(frame.shape[1])
        return w, h
    return None


def build_preview_media_metadata_text(
    *,
    file_type: Optional[str],
    media_path: Any,
    fps: float,
    max_frame_number: int,
    media_capture: Any,
    frame: Any,
    webcam_index: int = -1,
    webcam_backend: int = -1,
    screen_monitor_index: int = -1,
) -> str:
    """
    Multi-line summary of main media metadata for the preview overlay.
    """
    if not file_type:
        return ""

    if isinstance(media_path, bool) or media_path is None:
        path_str: Optional[str] = None
    else:
        path_str = str(media_path)

    path_obj = Path(path_str) if path_str else None
    ext = (path_obj.suffix.upper().lstrip(".") if path_obj and path_obj.suffix else "") or "—"

    if file_type == "image":
        wh = _frame_display_size(frame)
        if wh:
            w, h = wh
            return f"Image · {ext} · {w}×{h}"
        return f"Image · {ext}"

    if file_type == "webcam":
        backend_lbl = _opencv_backend_display_name(webcam_backend)
        w = h = 0
        fps_dev = 0.0
        if media_capture is not None and getattr(media_capture, "isOpened", lambda: False)():
            w = int(media_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(media_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps_dev = float(media_capture.get(cv2.CAP_PROP_FPS) or 0.0)
        wh = _frame_display_size(frame)
        if wh:
            w, h = wh
        line1 = f"Webcam · index {webcam_index} · {backend_lbl}"
        if w > 0 and h > 0:
            line2 = (
                f"{w}×{h} · {fps_dev:.1f} fps (device)"
                if fps_dev > 0
                else f"{w}×{h}"
            )
        else:
            line2 = "—" if fps_dev <= 0 else f"{fps_dev:.1f} fps (device)"
        return f"{line1}\n{line2}"

    if file_type == "screen":
        w = h = 0
        fps_cap = 0.0
        if media_capture is not None and getattr(media_capture, "isOpened", lambda: False)():
            w = int(media_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(media_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps_cap = float(media_capture.get(cv2.CAP_PROP_FPS) or 0.0)
        wh = _frame_display_size(frame)
        if wh:
            w, h = wh
        mon = int(screen_monitor_index) if screen_monitor_index >= 0 else 1
        line1 = f"Screen capture · mss monitor {mon}"
        if w > 0 and h > 0:
            line2 = (
                f"{w}×{h} · {fps_cap:.1f} fps (target)"
                if fps_cap > 0
                else f"{w}×{h}"
            )
        else:
            line2 = "—" if fps_cap <= 0 else f"{fps_cap:.1f} fps (target)"
        return f"{line1}\n{line2}"

    if file_type != "video":
        return ""

    fourcc = "—"
    cw = ch = 0
    if media_capture is not None and getattr(media_capture, "isOpened", lambda: False)():
        fourcc = cv_fourcc_to_tag(media_capture.get(cv2.CAP_PROP_FOURCC))
        cw = int(media_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        ch = int(media_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    wh = _frame_display_size(frame)
    if wh:
        disp = f"{wh[0]}×{wh[1]}"
    elif cw > 0 and ch > 0:
        disp = f"{cw}×{ch}"
    else:
        disp = "—"

    nf = max_frame_number + 1
    fps_eff = float(fps or 0)
    if media_capture is not None and getattr(media_capture, "isOpened", lambda: False)():
        cap_fps = float(media_capture.get(cv2.CAP_PROP_FPS) or 0)
        if cap_fps > 0:
            fps_eff = cap_fps
    if fps_eff > 0:
        fps_str = f"{fps_eff:.3f}".rstrip("0").rstrip(".")
        dur = format_media_duration_hms(nf / fps_eff)
    else:
        fps_str = "—"
        dur = "—"

    line1 = f"{ext} · {disp} · {fourcc}"
    line2 = f"{fps_str} fps · {dur}"
    return f"{line1}\n{line2}"
