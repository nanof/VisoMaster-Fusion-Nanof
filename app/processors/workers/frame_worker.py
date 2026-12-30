import traceback
from collections.abc import Mapping
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, NamedTuple, Optional, cast
import os
import threading
import queue
import copy
import math
import time
from math import ceil, floor
from app.ui.widgets import widget_components
import torch
from skimage import transform as trans
import kornia.enhance as ke
import kornia.color as kc
import kornia.geometry.transform as kgm

from torchvision.transforms import v2
import torchvision

import numpy as np
import torch.nn.functional as F
import cv2

from app.processors import iris_color
from app.processors.step_times import (
    OTHER,
    phase,
    shared_model_run,
    step_times,
    timed,
)
from app.processors.utils import faceutil
from app.processors.utils import cuda_sync

from app.helpers.miscellaneous import (
    ParametersDict,
    coerce_similarity_threshold,
    copy_mapping_data,
    detector_input_size_from_control,
    rgb_hwc_uint8_numpy_to_torch_chw,
    rgb_uint8_to_bgr_contiguous,
    find_best_target_match,
    get_scaling_transforms,
    draw_bounding_boxes_on_detected_faces,
    draw_head_yaw_ring_on_faces,
    paint_landmarks_on_image,
    is_detected_face_eligible_for_matching,
    keypoints_adjustments,
    get_grid_for_pasting,
    read_image_file,
)
from app.processors.face_attributes import (
    gender_filter_mode,
    skip_swap_for_gender_appearance_filter,
)
from app.helpers.cuda_timeline import nvtx_range
from app.helpers.gpu_frame import GpuFrame
from app.helpers.vr_geometry import VRGeometry, rays_to_frame_pixels
from app.helpers.swap_all_match import (
    checked_input_face_buttons,
    pinned_indices_from_checked,
    swap_all_assignment_mode,
    swap_all_match_active,
)
from app.helpers.typing_helper import ParametersTypes
from app.processors.frame_enhancers import FrameEnhancers
from app.processors.frame_edits import FrameEdits

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow

torchvision.disable_beta_transforms_warning()


_PERF_BUNDLE_FLAGS = frozenset(
    {
        "VISIOMASTER_PERF_LOG",
        "VISIOMASTER_PERF_STAGES",
        "VISIOMASTER_PERF_SWAP_CORE",
        "VISIOMASTER_PERF_LP_STITCH",
    }
)


def _pipeline_profile_collect_enabled(main_window: "MainWindow") -> bool:
    return (
        _env_flag("VISIOMASTER_PERF_STAGES")
        or bool(main_window.control.get("PipelineProfileOverlayEnableToggle", False))
        or bool(main_window.control.get("PipelineProfileDockEnableToggle", False))
    )


def _pipeline_profile_cuda_sync(main_window: "MainWindow") -> bool:
    if main_window.models_processor.device != "cuda" or not torch.cuda.is_available():
        return False
    return bool(
        main_window.control.get("PipelineProfileGpuSyncToggle", False)
    ) or _env_flag("VISIOMASTER_PERF_STAGES")


def _env_flag(name: str) -> bool:
    """
    Single switch for baseline telemetry: set VISIOMASTER_PERF_BUNDLE=1 to enable
    PERF_LOG, PERF_STAGES and PERF_SWAP_CORE together.
    """
    v = os.environ.get(name, "").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if name in _PERF_BUNDLE_FLAGS:
        return os.environ.get("VISIOMASTER_PERF_BUNDLE", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
    return False


# Gender-filter telemetry lives at module scope on purpose: a FrameWorker is built
# per frame, so per-instance counters would reset before they could aggregate (and
# the "only log on change" guard would never dedupe anything).
_AUTO_RESTORE_SWAP_SETTINGS = (
    "SwapModelSelection",
    "SwapperResSelection",
    "DFMModelSelection",
    "PreSwapSharpnessDecimalSlider",
    "StrengthEnableToggle",
    "StrengthAmountSlider",
    "FaceRestorerUltraLightOnnxToggle",
)


class _AutoRestoreSettings(NamedTuple):
    enable: str
    auto: str
    hold: str
    # A kept strength is only good for these values.
    depends_on: tuple[str, ...]


_AUTO_RESTORE_SETTINGS = {
    1: _AutoRestoreSettings(
        enable="FaceRestorerEnableToggle",
        auto="FaceRestorerAutoEnableToggle",
        hold="FaceRestorerAutoHoldToggle",
        depends_on=(
            *_AUTO_RESTORE_SWAP_SETTINGS,
            "FaceRestorerTypeSelection",
            "FaceRestorerDetTypeSelection",
            "FaceFidelityWeightDecimalSlider",
            "FaceRestorerAutoSharpAdjustSlider",
        ),
    ),
    2: _AutoRestoreSettings(
        enable="FaceRestorerEnable2Toggle",
        auto="FaceRestorerAutoEnable2Toggle",
        hold="FaceRestorerAutoHold2Toggle",
        depends_on=(
            *_AUTO_RESTORE_SWAP_SETTINGS,
            "FaceRestorerType2Selection",
            "FaceRestorerDetType2Selection",
            "FaceFidelityWeight2DecimalSlider",
            "FaceRestorerAutoSharpAdjust2Slider",
            # It works on what the first restorer leaves.
            "FaceRestorerEnable2EndToggle",
            "FaceRestorerEnableToggle",
            "FaceRestorerTypeSelection",
            "FaceRestorerDetTypeSelection",
            "FaceFidelityWeightDecimalSlider",
            "FaceRestorerBlendSlider",
            "FaceRestorerAutoEnableToggle",
            "FaceRestorerAutoSharpAdjustSlider",
        ),
    ),
}
_GENDER_LOG_LOCK = threading.Lock()
_GENDER_TIMING_REPORT_EVERY = 60
_gender_timing_acc: list[float] = [0.0, 0.0, 0.0]  # total ms, faces, frames
_gender_filter_last_report: tuple[str, int, int] | None = None


def _accumulate_gender_timing(dt_ms: float, face_count: int) -> None:
    """Aggregate GenderAge stage cost across frames; print every N frames."""
    with _GENDER_LOG_LOCK:
        _gender_timing_acc[0] += dt_ms
        _gender_timing_acc[1] += face_count
        _gender_timing_acc[2] += 1
        if _gender_timing_acc[2] < _GENDER_TIMING_REPORT_EVERY:
            return
        total_ms, faces, frames = _gender_timing_acc
        _gender_timing_acc[0] = _gender_timing_acc[1] = _gender_timing_acc[2] = 0.0
    print(
        f"[GENDER-TIMING] {total_ms / frames:.2f} ms/frame, "
        f"{int(faces)} faces over {int(frames)} frames "
        f"({total_ms / max(faces, 1.0):.2f} ms/face)",
        flush=True,
    )


def _report_gender_filter_outcome(mode: str, skipped: int, total: int) -> None:
    """Log the filter outcome only when it changes, so playback is not spammed."""
    global _gender_filter_last_report
    report = (mode, skipped, total)
    with _GENDER_LOG_LOCK:
        if _gender_filter_last_report == report:
            return
        _gender_filter_last_report = report
    print(
        f"[INFO] Gender filter '{mode}': skipping {skipped} of "
        f"{total} detected face(s).",
        flush=True,
    )


def _batched_swap_name(*args, **_) -> str:
    return f"Swap ({args[6]})"


def _secondary_swap_name(_worker, _faces, _face_512, sec_model, *_, **__) -> str:
    return f"Swap ({sec_model})"


class _GatherPrePrimaryRestorer(BaseException):
    """swap_core signals PERF-008 gather: primary ORT batch will run before paste."""

    __slots__ = ()


class _PerfStageCollector:
    """GPU-aware stage timings: optional cuda.synchronize() between marks."""

    def __init__(self, cuda_sync: bool) -> None:
        self.cuda_sync = cuda_sync
        self._t0 = time.perf_counter()
        self._last = self._t0
        self.stages: list[tuple[str, float]] = []

    def mark(self, name: str) -> None:
        if self.cuda_sync:
            torch.cuda.synchronize()
        now = time.perf_counter()
        self.stages.append((name, (now - self._last) * 1000.0))
        self._last = now

    def to_payload(self) -> dict[str, Any]:
        if self.cuda_sync:
            torch.cuda.synchronize()
        total = (time.perf_counter() - self._t0) * 1000.0
        return {
            "stages": list(self.stages),
            "total_ms": float(total),
        }

    def emit(
        self, frame_num: int, worker_name: str, label: str = "[PERF-STAGES]"
    ) -> None:
        if not _env_flag("VISIOMASTER_PERF_STAGES"):
            return
        payload = self.to_payload()
        total = payload["total_ms"]
        parts = " ".join(f"{n}={ms:.2f}" for n, ms in payload["stages"])
        print(
            f"{label} frame={frame_num} worker={worker_name} "
            f"{parts}ms total={total:.2f}ms",
            flush=True,
        )


def _requires_203_landmarks(parameters: Mapping, edit_enabled: bool) -> bool:
    """True if a feature in use for some face strictly needs the 203 landmarks."""
    editing = (
        "FaceEditorEnableToggle",
        "FaceMakeupEnableToggle",
        "HairMakeupEnableToggle",
        "EyeBrowsMakeupEnableToggle",
        "LipsMakeupEnableToggle",
    )
    always = ("FaceExpressionEnableBothToggle", "AutoMouthExpressionEnableToggle")
    keys = always + editing if edit_enabled else always
    return any(
        face_params.get(key, False)
        for face_params in parameters.values()
        if isinstance(face_params, Mapping)
        for key in keys
    )


class FrameWorker(threading.Thread):
    """
    Worker thread responsible for processing a single video frame or image.
    Can operate in two modes:
    1. Pool Worker: Persistently runs, fetching tasks from a queue.
    2. Single Frame Worker: Runs once for a specific frame (e.g., UI preview).

    Handles the entire pipeline: Detection -> Swapping -> Enhancement -> Post-processing.
    """

    # FW-QUAL-10: frozenset of GhostFace model names for cleaner membership tests
    GHOSTFACE_MODELS = frozenset({"GhostFace-v1", "GhostFace-v2", "GhostFace-v3"})
    HYPERSWAP_MODELS = frozenset({"HyperSwap-v1", "HyperSwap-v2", "HyperSwap-v3"})
    BLENDSWAP_MODELS = frozenset({"BlendSwap-256"})
    UNIFACE_MODELS = frozenset({"UniFace-256"})
    REHIFACE_MODELS = frozenset({"ReHiFace-S"})
    # Aligned to the centred 0.8877x "inswapper128" crop; the remaining ArcFace
    # swappers use the canonical arcface128 one.
    INSWAPPER_TEMPLATE_MODELS = frozenset(
        {
            "Inswapper128",
            "InStyleSwapper256 Version A",
            "InStyleSwapper256 Version B",
            "InStyleSwapper256 Version C",
            "DeepFaceLive (DFM)",
        }
    )
    # Pixel-space dual-swap: models that share Inswapper128ArcFace (w600k).
    _SECONDARY_SWAPPER_ARCFACE_MODELS = frozenset(
        {
            "Inswapper128",
            "AlphaFace",
            "InStyleSwapper256 Version A",
            "InStyleSwapper256 Version B",
            "InStyleSwapper256 Version C",
            "SimSwap512-CrossFace",
            "ReHiFace-S",
            "BlendSwap-256",
            "UniFace-256",
        }
    )
    # Backward-compatible alias used by tests and older call sites.
    _SECONDARY_SWAPPER_COMPATIBLE_MODELS = _SECONDARY_SWAPPER_ARCFACE_MODELS

    # Q-IMP-01: interpolation mode constants for face alignment
    _BICUBIC_INTERP = "bicubic"
    _BILINEAR_INTERP = "bilinear"

    # Q-QUAL-03: EMA alpha for AutoColor reference statistics
    _COLOR_EMA_ALPHA: float = 0.30

    # P3-06: reusable GaussianBlur for _fix_drift_and_texture (stateless, device-agnostic)
    _DRIFT_TEXTURE_BLUR = v2.GaussianBlur(kernel_size=5, sigma=1.0)

    # Q-IMP-04: minimum face bounding-box side length (pixels) to process
    _MIN_FACE_PIXELS: int = 20
    # FW-PERF-11: Auto Restore sharpness search uses this max side (area resize) — ~4× fewer
    # pixels than 512² per score call; final blend still uses full-res tensors.
    _AUTO_RESTORE_SCORE_MAX_SIDE: int = 256
    preview_generation: int

    def __init__(
        self,
        main_window: "MainWindow",
        # Pool worker args (frame_queue is a task queue)
        frame_queue: queue.Queue | None = None,
        worker_id: int = -1,
        # Single-frame worker args
        frame: np.ndarray | None = None,
        frame_number: int = -1,
        is_single_frame: bool = False,
    ):
        """
        Initialises a FrameWorker thread.

        The worker operates in one of two modes:
          - **Pool mode** (frame_queue is not None, worker_id >= 0): runs continuously,
            pulling 8- or 9-tuples: last element is optional feeder CHW uint8 tensor when
            sequential detection already uploaded the frame to the device.
          - **Single-frame mode** (frame_queue is None): processes one frame supplied at
            construction time and then exits.

        Args:
            main_window:    Application MainWindow — provides access to models, parameters,
                            target faces, and control settings.
            frame_queue:    Shared task queue for pool-mode workers; ``None`` in single-frame mode.
            worker_id:      Integer identifier used to name the thread; ``-1`` in single-frame mode.
            frame:          Pre-read frame (RGB ndarray) for single-frame mode; ``None`` in pool mode.
            frame_number:   Frame index corresponding to *frame*; ``-1`` in pool mode.
            is_single_frame: ``True`` when this is a one-shot single-frame worker.
        """
        super().__init__()
        # This event will be used to signal the thread to stop
        self.stop_event = threading.Event()

        # Scaling transforms (initialized in set_scaling_transforms)
        self.t512: Optional[v2.Resize] = None
        self.t384: Optional[v2.Resize] = None
        self.t256: Optional[v2.Resize] = None
        self.t128: Optional[v2.Resize] = None
        self.interpolation_get_cropped_face_kps: Optional[v2.InterpolationMode] = None
        self.interpolation_original_face_128_384: Optional[v2.InterpolationMode] = None
        self.interpolation_original_face_512: Optional[v2.InterpolationMode] = None
        self.interpolation_Untransform: Optional[v2.InterpolationMode] = None
        self.interpolation_scaleback: Optional[v2.InterpolationMode] = None
        self.t256_face: Optional[v2.Resize] = None
        self.interpolation_expression_faceeditor_back: Optional[
            v2.InterpolationMode
        ] = None
        self.interpolation_block_shift: Optional[v2.InterpolationMode] = None
        # FW-PERF-5: promote frequently-used inline Resize objects to instance
        # attributes so they are not reconstructed on every swap_core call
        self.t512_mask: Optional[v2.Resize] = None
        self.t128_mask: Optional[v2.Resize] = None
        self.t256_near: Optional[v2.Resize] = None
        # FW-MEM-01: Gabor kernel cache as LRU-bounded OrderedDict
        from collections import OrderedDict as _OrderedDict

        self._gabor_kernels_cache: _OrderedDict = (
            _OrderedDict()
        )  # keyed by (kernel_size,sigma,lambd,gamma,psi,N,device_str)
        # FW-MEM-02: resize-object cache — bounded LRU to avoid accumulating
        # v2.Resize instances for every unique (H, W, interp) combination seen
        # across variable-resolution inputs.
        self._resize_cache: _OrderedDict = _OrderedDict()
        self._RESIZE_CACHE_MAX = (
            40  # swap_core uses many dynamic (H,W) bilinear+AA pairs
        )
        self._gaussian_blur_cache: _OrderedDict = _OrderedDict()
        self._GAUSSIAN_BLUR_CACHE_MAX = 48
        # FW-PERF-15: Border mask at 128² depends only on sliders; swap_core + VR can call
        # get_border_mask multiple times per frame with identical parameters.
        self._border_mask_128_cache: _OrderedDict = _OrderedDict()
        self._BORDER_MASK_128_CACHE_MAX = 8
        # FW-PERF-11: v2.GaussianBlur chain for face_restorer_auto blur fallback (lazy-built)
        self._auto_restore_blur_chain: list[v2.GaussianBlur] | None = None
        self._face_id_by_bucket: Dict[int, str] = {}
        self._d2h_pin_hwc: torch.Tensor | None = None
        self._d2h_pin_shape: tuple[int, ...] | None = None

        # --- Architecture References ---
        self.main_window = main_window
        self.models_processor = main_window.models_processor
        self.video_processor = main_window.video_processor

        # Initialize Helpers
        self.frame_enhancers = FrameEnhancers(self.models_processor)
        self.frame_edits = FrameEdits(self.models_processor)

        # Mode-specific args
        self.frame_queue = frame_queue  # This is now the TASK queue
        self.worker_id = worker_id

        # Single-frame data
        self.frame: Any = frame  # Will be None in pool mode until a task is dequeued
        self.busy = False  # Pool mode: True while a frame is being processed
        self.frame_number = (
            frame_number  # Will be -1 in pool mode until a task is dequeued
        )
        self.is_single_frame = is_single_frame
        self.preview_generation = 0

        # Determine mode & Thread Name
        self.is_pool_worker = (frame_queue is not None) and (worker_id != -1)

        if self.is_pool_worker:
            self.name = f"FrameWorker-Pool-{worker_id}"
        else:
            self.name = f"FrameWorker-Single-{frame_number}"

        self.parameters: Dict[
            str, ParametersTypes
        ] = {}  # Will be populated from main_window.parameters or task

        # This frame's place in the hair smoothing sequence (pool workers only).
        self._hair_frame: Any = None

        self.last_processed_frame_number = -1
        self._recast_last_frame_number = -1
        self.last_detected_faces: list = []

        # VR-specific tracking state (kept separate from standard-mode state so
        # switching modes does not corrupt either path's detection interval logic)
        self.last_detected_faces_vr: list = []
        self.last_processed_frame_number_vr: int = -1

        # VR specific constants
        self.VR_PERSPECTIVE_RENDER_SIZE = 512  # Pixels, for rendering perspective crops
        # VR-13: renamed from VR_DYNAMIC_FOV_PADDING_FACTOR and set to 1.5
        self.VR_FOV_SCALE_FACTOR = 1.5  # Scale factor for dynamic FOV calculation
        self.is_view_face_compare: bool = False
        self.is_view_face_mask: bool = False
        self.lock = threading.Lock()
        self._tracker_lock = threading.Lock()  # BT-06: guard self.tracker access

        # FW-ROBUST-05: initialize feeder state dict so worker-thread reads never see NameError
        self.local_control_state_from_feeder: dict = {}

        # VR converter cache (VR-08)
        # VR helpers loaded lazily on first VR frame (see _process_frame_vr180).
        self._vr_converter: Any = None
        self._vr_geometry: Any = None
        # Improvement K: cache PerspectiveConverter across frames (same lifetime as E2P converter)
        self._vr_p2e_converter: Any = None
        # Tracked separately from _vr_geometry: _vr_geometry is updated by the E2P branch
        # before the P2E check executes, making them always equal and preventing P2E recreation
        # on geometry change.  This dedicated attribute fixes that race.
        self._vr_p2e_geometry: Any = None
        # VR-MEM-03: per-worker frame counter for periodic CUDA allocator flush
        self._vr_processed_count: int = 0

        # Accumulated swap_core stage ms for pipeline profile (sum over faces / frame).
        self._swap_core_stage_accum: dict[str, float] = {}
        # Phase 6: reuse dynamic side mask when geometry + params match (per frame).
        self._dynamic_side_mask_cache: dict[tuple[Any, ...], torch.Tensor] = {}

        # Dirty-check cache for set_scaling_transforms (FW-PERF-07)
        self._last_scaling_control: dict | None = None
        # Separate dirty-check for VR path — keys differ from standard path
        # so they must not share the same variable or they constantly invalidate each other.
        self._last_vr_scaling_control: dict | None = None

        # Restore Eyes "smart close": temporal EMA on 203-pt eye aperture ratios (per track).
        self._restore_eyes_close_ema: dict[int, tuple[float, float]] = {}
        # Laplacian baseline per track for pixel-assisted blink detection on target crop.
        self._restore_eyes_close_pix_max: dict[int, float] = {}
        self._RESTORE_EYES_CLOSE_EMA_MAX: int = 64

        # Q-QUAL-03: EMA over per-face AutoColor reference statistics to reduce flicker.
        # Bounded LRU: keyed by embedding bytes (one entry per unique target face seen).
        # Typical usage: 1–10 entries.  Cap at 32 to handle large session edge cases.
        self._color_stats_ema: _OrderedDict = _OrderedDict()
        self._COLOR_STATS_EMA_MAX = 32
        # PERF-009: primary restorer subsample — per (worker, track, type, H, W) delta reuse.
        self._face_restorer_subsample_cache: _OrderedDict = _OrderedDict()
        self._FACE_RESTORER_SUBSAMPLE_CACHE_MAX = 48

        # Mouth action detection score (set per-face call in _detect_mouth_action_score)
        self._mouth_action_score: float = 0.0

        self.precomputed_bboxes: Optional[list] = None
        # Faces and landmarks found by this worker when the feeder supplied none.
        self._detected_bboxes: Optional[list] = None
        self._detected_kpss: Optional[list] = None
        self._detected_kpss_5: Optional[list] = None
        self.precomputed_kpss_5: Optional[list] = None
        self.precomputed_kpss: Optional[list] = None
        self.precomputed_kpss_203: Optional[list] = None
        self.precomputed_track_ids: list[int] | None = None
        self._feeder_perf_from_task: dict[str, float] | None = None
        # CHW uint8 frame tensor from feeder sequential detect (avoids duplicate H2D)
        self._feeder_chw_tensor: Optional[torch.Tensor] = None

        # Feeder-ordered Swap-all-by-index indices (detection index → input slot)
        self.precomputed_rr_input_indices: list[int] | None = None

        # --- OPTIMIZATION: Cached Convolution Kernels (VRAM) ---
        # Pre-allocating mathematical filters prevents massive CPU-to-GPU
        # allocation overheads during the binary search loops (sharpness_score).
        device = self.models_processor.get_effective_torch_device()
        self.kernel_lap = torch.tensor(
            [[0, 1, 0], [1, -4, 1], [0, 1, 0]], device=device, dtype=torch.float32
        ).view(1, 1, 3, 3)

        self.kernel_sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=device, dtype=torch.float32
        ).view(1, 1, 3, 3)
        self.kernel_sobel_y = self.kernel_sobel_x.transpose(2, 3)

        # Optional dedicated stream when Settings → Separate CUDA streams is enabled.
        use_sep = main_window.control.get("PipelineSeparateCudaStreamsToggle", False)
        self.worker_stream = (
            torch.cuda.Stream()
            if (use_sep and device == "cuda" and torch.cuda.is_available())
            else None
        )

    def set_scaling_transforms(self, control_params):
        """Initializes the torchvision transforms based on user interpolation settings."""
        (
            self.t512,
            self.t384,
            self.t256,
            self.t128,
            self.interpolation_get_cropped_face_kps,
            self.interpolation_original_face_128_384,
            self.interpolation_original_face_512,
            self.interpolation_Untransform,
            self.interpolation_scaleback,
            self.t256_face,
            self.interpolation_expression_faceeditor_back,
            self.interpolation_block_shift,
        ) = get_scaling_transforms(control_params)

        # Pass relevant transforms to FrameEdits helper
        self.frame_edits.set_transforms(
            self.t256_face, self.interpolation_expression_faceeditor_back
        )

        # FW-PERF-5: initialize promoted inline transforms once here
        self.t512_mask = v2.Resize(
            (512, 512), interpolation=v2.InterpolationMode.BILINEAR, antialias=True
        )
        self.t128_mask = v2.Resize(
            (128, 128), interpolation=v2.InterpolationMode.BILINEAR, antialias=True
        )
        self.t256_near = v2.Resize(
            (256, 256), interpolation=v2.InterpolationMode.NEAREST, antialias=False
        )

    def _get_cached_resize_bilinear_aa(self, h: int, w: int) -> v2.Resize:
        """LRU v2.Resize (bilinear, antialias=True) for dynamic face/swap sizes."""
        hi, wi = int(h), int(w)
        interp = v2.InterpolationMode.BILINEAR
        key = (hi, wi, interp, True)
        d = self._resize_cache
        if key in d:
            d.move_to_end(key)
            return d[key]
        if len(d) >= self._RESIZE_CACHE_MAX:
            d.popitem(last=False)
        op = v2.Resize((hi, wi), interpolation=interp, antialias=True)
        d[key] = op
        return op

    def _get_cached_gaussian_blur(
        self, kernel_size: int, sigma: float | tuple[float, ...]
    ) -> v2.GaussianBlur:
        """LRU v2.GaussianBlur for slider-driven kernels (swap_core / masks)."""
        ks = int(kernel_size)
        if isinstance(sigma, tuple):
            key = (ks, tuple(round(float(x), 8) for x in sigma))
            sig_arg: float | tuple[float, ...] = sigma
        else:
            sig_f = float(sigma)
            key = (ks, round(sig_f, 8))
            sig_arg = sig_f
        d = self._gaussian_blur_cache
        if key in d:
            d.move_to_end(key)
            return d[key]
        if len(d) >= self._GAUSSIAN_BLUR_CACHE_MAX:
            d.popitem(last=False)
        op = v2.GaussianBlur(ks, sigma=sig_arg)
        d[key] = op
        return op

    @staticmethod
    def _original_frame_bgr(frame_rgb: np.ndarray | GpuFrame) -> np.ndarray:
        if isinstance(frame_rgb, GpuFrame):
            return frame_rgb.bgr()
        return rgb_uint8_to_bgr_contiguous(frame_rgb)

    def _hwc_rgb_uint8_from_chw_tensor(self, chw_uint8: torch.Tensor) -> np.ndarray:
        """CHW uint8 tensor → contiguous HWC uint8 numpy (RGB). Pinned path on CUDA."""
        if (
            chw_uint8.device.type == "cuda"
            and torch.cuda.is_available()
            and not _env_flag("VISIOMASTER_DISABLE_PINNED_D2H")
        ):
            hwc = chw_uint8.permute(1, 2, 0).contiguous()
            shape = tuple(int(x) for x in hwc.shape)
            if self._d2h_pin_hwc is None or self._d2h_pin_shape != shape:
                self._d2h_pin_hwc = torch.empty(
                    shape, dtype=torch.uint8, device="cpu", pin_memory=True
                )
                self._d2h_pin_shape = shape
            self._d2h_pin_hwc.copy_(hwc, non_blocking=True)
            cuda_sync.blocking_stream_sync()
            return np.ascontiguousarray(self._d2h_pin_hwc.numpy())
        x = chw_uint8.permute(1, 2, 0).contiguous()
        if x.device.type != "cpu":
            x = x.cpu()
        return np.ascontiguousarray(x.numpy())

    def run(self):
        """
        Main thread execution loop.
        - In Pool Mode: Loops, gets tasks from self.frame_queue, calls process_and_emit_task().
        - In Single-Frame Mode: Calls process_and_emit_task() just once.
        """
        if self.is_pool_worker:
            # --- Pool Worker Mode ---
            while not self.stop_event.is_set():
                fetched = False
                task_queue = self.frame_queue
                try:
                    task = self.frame_queue.get(timeout=1.0)
                    fetched = True

                    if task is None:
                        # Poison pill received: Exit the loop
                        print(f"[INFO] {self.name} received poison pill. Exiting.")
                        break  # 'finally' will call task_done()

                    if self.stop_event.is_set():
                        # Stopped while waiting, discard task
                        break  # 'finally' will call task_done()

                    if len(task) >= 12:
                        (
                            self.frame_number,
                            self.frame,
                            local_params_from_feeder,
                            local_control_from_feeder,
                            self.precomputed_bboxes,
                            self.precomputed_kpss_5,
                            self.precomputed_kpss,
                            self.precomputed_kpss_203,
                            _feeder_perf_task,
                            self._feeder_chw_tensor,
                            self.precomputed_track_ids,
                            self.precomputed_rr_input_indices,
                        ) = task[:12]
                    elif len(task) >= 11:
                        (
                            self.frame_number,
                            self.frame,
                            local_params_from_feeder,
                            local_control_from_feeder,
                            self.precomputed_bboxes,
                            self.precomputed_kpss_5,
                            self.precomputed_kpss,
                            self.precomputed_kpss_203,
                            _feeder_perf_task,
                            self._feeder_chw_tensor,
                            self.precomputed_track_ids,
                        ) = task[:11]
                        self.precomputed_rr_input_indices = None
                    elif len(task) >= 10:
                        (
                            self.frame_number,
                            self.frame,
                            local_params_from_feeder,
                            local_control_from_feeder,
                            self.precomputed_bboxes,
                            self.precomputed_kpss_5,
                            self.precomputed_kpss,
                            _feeder_perf_task,
                            self._feeder_chw_tensor,
                            self.precomputed_track_ids,
                        ) = task[:10]
                        self.precomputed_kpss_203 = None
                        self.precomputed_rr_input_indices = None
                    elif len(task) >= 9:
                        (
                            self.frame_number,
                            self.frame,
                            local_params_from_feeder,
                            local_control_from_feeder,
                            self.precomputed_bboxes,
                            self.precomputed_kpss_5,
                            self.precomputed_kpss,
                            _feeder_perf_task,
                            self._feeder_chw_tensor,
                        ) = task[:9]
                        self.precomputed_kpss_203 = None
                        self.precomputed_track_ids = None
                        self.precomputed_rr_input_indices = None
                    else:
                        (
                            self.frame_number,
                            self.frame,
                            local_params_from_feeder,
                            local_control_from_feeder,
                            self.precomputed_bboxes,
                            self.precomputed_kpss_5,
                            self.precomputed_kpss,
                            _feeder_perf_task,
                        ) = task
                        self.precomputed_kpss_203 = None
                        self._feeder_chw_tensor = None
                        self.precomputed_track_ids = None
                        self.precomputed_rr_input_indices = None
                    self._feeder_perf_from_task: dict[str, float] | None = (
                        _feeder_perf_task
                        if isinstance(_feeder_perf_task, dict)
                        else None
                    )

                    # Store them locally in the worker
                    self.parameters = local_params_from_feeder
                    self.local_control_state_from_feeder = local_control_from_feeder

                    self._hair_frame = self.video_processor.hair_mask_smoother.begin(
                        self.frame_number
                    )
                    self.busy = True
                    self.process_and_emit_task()

                except queue.Empty:
                    # Timeout occurred, just loop again to check stop_event
                    continue
                except Exception as e:
                    # An error happened *during* processing
                    print(
                        f"[ERROR] Error in {self.name} (frame {self.frame_number}): {e}"
                    )
                    traceback.print_exc()

                finally:
                    # This block executes *no matter what* (success, exception, or break)
                    self.busy = False
                    if self._hair_frame is not None:
                        self.video_processor.hair_mask_smoother.finish(self._hair_frame)
                        self._hair_frame = None
                    # Poison pills count too: a recording ends when nothing is pending.
                    if fetched:
                        try:
                            task_queue.task_done()
                        except ValueError:
                            # Safe to ignore if queue was cleared externally
                            pass

        else:
            # --- Single-Frame Mode ---
            self._feeder_perf_from_task = None
            if self.stop_event.is_set():
                print(f"[WARN] {self.name} cancelled before start.")
                return
            try:
                # Single-Frame worker MUST use the *current* global state
                # to reflect immediate UI changes.
                with self.main_window.models_processor.model_lock:
                    local_parameters_copy = copy.deepcopy(self.main_window.parameters)
                    local_control_copy = copy.deepcopy(self.main_window.control)

                # Ensure parameter dicts exist (failsafe for new faces)
                active_target_face_ids = list(self.main_window.target_faces.keys())
                for face_id_key in active_target_face_ids:
                    if str(face_id_key) not in local_parameters_copy:
                        local_parameters_copy[str(face_id_key)] = (
                            self.main_window.default_parameters.copy()
                        )

                # Store locally
                self.parameters = local_parameters_copy
                self.local_control_state_from_feeder = local_control_copy
                # Lip-sync falls back to these: they must not be of the previous frame.
                self._detected_bboxes = None
                self._detected_kpss = None
                self._detected_kpss_5 = None
                self._set_precomputed_detection(
                    self.video_processor.detection_from_playback(
                        self.frame_number,
                        self.frame.shape,
                        local_control_copy,
                        needs_203=_requires_203_landmarks(
                            local_parameters_copy,
                            self.main_window.editFacesButton.isChecked(),
                        ),
                    )
                )

                # Run once
                self.process_and_emit_task()
            except Exception as e:
                print(f"[ERROR] Error in {self.name}: {e}")
                traceback.print_exc()
            finally:
                # This worker can be reused for another frame or image.
                self._set_precomputed_detection(None)

    def _set_precomputed_detection(self, detection: tuple | None) -> None:
        (
            self.precomputed_bboxes,
            self.precomputed_kpss_5,
            self.precomputed_kpss,
            self.precomputed_kpss_203,
            self.precomputed_track_ids,
        ) = detection or (None,) * 5

    def process_and_emit_task(self):
        """
        Processes self.frame using the configured parameters and emits the result signal.
        Does NOT interact with the task queue.
        """
        # Snapshot original RGB frame BEFORE the try block so the except handler
        # always has a valid fallback regardless of where the exception is thrown.
        _fallback_frame_rgb = self.frame
        try:
            import contextlib

            self._pipeline_profile_merged = None
            if self.models_processor.uses_cuda_ep_for_thread():
                self.models_processor._sync_torch_cuda_device()

            # Setup the dedicated asynchronous context for HPC parallel processing
            stream_context = (
                torch.cuda.stream(self.worker_stream)
                if self.worker_stream
                else contextlib.nullcontext()
            )

            with nvtx_range("VisoMaster/worker/process_frame"), stream_context:
                self._maybe_reset_recast_ref_for_timeline_jump()
                local_control_state = self.local_control_state_from_feeder
                _profile_collect = _pipeline_profile_collect_enabled(self.main_window)

                # FW-RACE-04: use local variables instead of instance-level assignments
                # to prevent cross-frame data races in the pool worker.
                is_view_face_compare = self.main_window.faceCompareCheckBox.isChecked()
                is_view_face_mask = self.main_window.faceMaskCheckBox.isChecked()
                # Keep instance attrs consistent so downstream helpers that still reference
                # them (e.g. swap_core) see the same values.
                self.is_view_face_compare = is_view_face_compare
                self.is_view_face_mask = is_view_face_mask

                # FW-RACE-02: snapshot Qt button states into the feeder dict so worker
                # threads never call .isChecked() concurrently on the same Qt object.
                local_control_state["swap_enabled"] = (
                    self.main_window.swapfacesButton.isChecked()
                )
                local_control_state["edit_enabled"] = (
                    self.main_window.editFacesButton.isChecked()
                )

                # Determine if processing is needed
                needs_processing = (
                    local_control_state.get("swap_enabled", True)
                    or local_control_state.get("edit_enabled", True)
                    or local_control_state.get("FrameEnhancerEnableToggle", False)
                    or local_control_state.get(
                        "VR180ModeEnableToggle", False
                    )  # Always processes in this mode
                    or is_view_face_compare
                    or is_view_face_mask
                )

                _perf_log = _env_flag("VISIOMASTER_PERF_LOG")

                if needs_processing:
                    # Ensure input frame is C-contiguous for PyTorch/OpenCV compatibility
                    if (
                        not isinstance(self.frame, GpuFrame)
                        and not self.frame.flags["C_CONTIGUOUS"]
                    ):
                        self.frame = np.ascontiguousarray(self.frame)

                    _t0 = time.perf_counter() if _perf_log else 0.0

                    # Process Frame (returns BGR, uint8)
                    with step_times.part("swap", OTHER, paused=self.is_single_frame):
                        processed_frame_bgr_np_uint8 = self.process_frame(
                            local_control_state, self.stop_event
                        )
                    if not self.is_single_frame:
                        step_times.frame_finished()

                    if _perf_log:
                        if (
                            self.models_processor.device == "cuda"
                            and torch.cuda.is_available()
                        ):
                            torch.cuda.synchronize()
                        _ms = (time.perf_counter() - _t0) * 1000.0
                        print(
                            f"[PERF] frame={self.frame_number} "
                            f"process_frame_ms={_ms:.2f} worker={self.name}",
                            flush=True,
                        )

                    # Ensure output is C-contiguous for Qt display
                    self.frame = np.ascontiguousarray(processed_frame_bgr_np_uint8)
                else:
                    # If no processing, convert RGB (feeder) → BGR for Qt/OpenCV display.
                    # Use cvtColor like the feeder path — faster than [:: -1] + ascontiguousarray.
                    _t_pt = (
                        time.perf_counter() if (_perf_log or _profile_collect) else 0.0
                    )
                    self.frame = self._original_frame_bgr(self.frame)
                    if _perf_log:
                        _ms_pt = (time.perf_counter() - _t_pt) * 1000.0
                        print(
                            f"[PERF] frame={self.frame_number} "
                            f"pass_through_ms={_ms_pt:.2f} worker={self.name}",
                            flush=True,
                        )
                    if _profile_collect:
                        _ms_prof = (time.perf_counter() - _t_pt) * 1000.0
                        self._pipeline_profile_merged = (
                            self._build_merged_pipeline_profile(
                                {
                                    "stages": [("pass_through", _ms_prof)],
                                    "total_ms": _ms_prof,
                                }
                            )
                        )

                # _hwc_rgb_uint8_from_chw_tensor already synchronizes the active CUDA stream
                # after D2H; avoid a second full stream sync here on every frame.

            # Check stop event again
            if self.stop_event.is_set():
                print(f"[INFO] {self.name} cancelled during process_frame.")
                return

            # Emit Signals directly with numpy.ndarray (JIT QPixmap creation is now handled by the GUI Thread)
            _prof_out = (
                getattr(self, "_pipeline_profile_merged", None)
                if _pipeline_profile_collect_enabled(self.main_window)
                else None
            )
            if (
                self.video_processor.file_type in ("webcam", "screen")
                and not self.is_single_frame
            ):
                self.video_processor.webcam_frame_processed_signal.emit(
                    self.frame, _prof_out
                )
            elif not self.is_single_frame:
                _af_boxes = getattr(self, "_antiflicker_face_boxes", None)
                if _af_boxes is not None:
                    # Written before the queued emit, so the GUI thread sees it.
                    self.video_processor.frame_face_boxes[self.frame_number] = _af_boxes
                self.video_processor.frame_processed_signal.emit(
                    self.frame_number, self.frame, _prof_out
                )
            else:  # Single frame processing (image or paused video)
                self.video_processor.single_frame_processed_signal.emit(
                    getattr(self, "preview_generation", 0),
                    self.frame_number,
                    self.frame,
                    _prof_out,
                )

        except Exception as e:
            print(f"[ERROR] Error in {self.name} (frame {self.frame_number}): {e}")
            traceback.print_exc()
            # Emit the original (unprocessed) frame as a fallback so the recording
            # metronome is never blocked waiting for a frame that will never arrive.
            # Single-frame mode has its own error recovery path.
            if (
                not self.stop_event.is_set()
                and not self.is_single_frame
                and isinstance(_fallback_frame_rgb, (np.ndarray, GpuFrame))
            ):
                try:
                    fallback_bgr = self._original_frame_bgr(_fallback_frame_rgb)
                    if self.video_processor.file_type in ("webcam", "screen"):
                        self.video_processor.webcam_frame_processed_signal.emit(
                            fallback_bgr
                        )
                    else:
                        self.video_processor.frame_processed_signal.emit(
                            self.frame_number, fallback_bgr, None
                        )
                except Exception as fb_err:
                    print(
                        f"[WARN] Fallback emit also failed for frame "
                        f"{self.frame_number}: {fb_err}"
                    )
        finally:
            self.models_processor.clear_thread_gpu_index()

    @timed("Denoiser")
    def _apply_denoiser_pass(
        self,
        image_tensor_cxhxw_uint8: torch.Tensor,
        control: dict,
        pass_suffix: str,
        kv_map: Dict | None,
        color_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Helper to run the diffusion-based denoiser (Ref-LDM).

        FW-QUAL-13: pass_suffix convention:
          - "Before"     → DenoiserUNetEnableBeforeRestorersToggle (before Restoration 1)
          - "AfterFirst" → DenoiserAfterFirstRestorerToggle (between Restoration 1 and 2)
          - "After"      → DenoiserAfterRestorersToggle (after Restoration 2)
        """
        use_exclusive_path = control.get("UseReferenceExclusivePathToggle", False)
        denoiser_seed_from_slider_val = int(control.get("DenoiserBaseSeedSlider", 1))

        denoiser_mode_key = f"DenoiserModeSelection{pass_suffix}"
        denoiser_mode_val = control.get(denoiser_mode_key, "Single Step (Fast)")

        ddim_steps_key = f"DenoiserDDIMStepsSlider{pass_suffix}"
        ddim_steps_val = int(control.get(ddim_steps_key, 20))

        cfg_scale_key = f"DenoiserCFGScaleDecimalSlider{pass_suffix}"
        cfg_scale_val = float(control.get(cfg_scale_key, 1.0))

        single_step_t_key = f"DenoiserSingleStepTimestepSlider{pass_suffix}"
        single_step_t_val = int(control.get(single_step_t_key, 1))

        sharpen_key = f"DenoiserLatentSharpeningDecimalSlider{pass_suffix}"
        sharpen_val = float(control.get(sharpen_key, 0.0))

        coarse_grain_val = (
            float(control.get("DenoiserCoarseGrainAmountDecimalSlider", 0.85))
            if control.get("DenoiserCoarseGrainReductionToggle", True)
            else 0.0
        )
        micro_grain_val = (
            float(control.get("DenoiserMicroGrainStrengthDecimalSlider", 0.15))
            if control.get("DenoiserMicroGrainToggle", False)
            else 0.0
        )
        enable_color_match = bool(control.get("DenoiserColorCorrectionToggle", True))

        if not kv_map:
            if use_exclusive_path:
                if control.get("CommandLineDebugEnableToggle", False):
                    print(
                        f"[ERROR] Denoiser {pass_suffix}: No source face for K/V, but 'Exclusive Reference Path' is ON. Skipping."
                    )
                return image_tensor_cxhxw_uint8

        denoised_image = self.models_processor.apply_denoiser_unet(
            image_tensor_cxhxw_uint8,
            reference_kv_map=kv_map,
            use_reference_exclusive_path=use_exclusive_path,
            denoiser_mode=denoiser_mode_val,
            base_seed=denoiser_seed_from_slider_val,
            denoiser_single_step_t=single_step_t_val,
            denoiser_ddim_steps=ddim_steps_val,
            denoiser_cfg_scale=cfg_scale_val,
            latent_sharpening_strength=sharpen_val,
            color_mask=color_mask,
            coarse_grain_reduction=coarse_grain_val,
            micro_grain_strength=micro_grain_val,
            enable_color_match=enable_color_match,
        )
        return torch.clamp(denoised_image, 0, 255)

    def _arc_model_for_detected_embeddings(self, control: dict) -> str:
        """ArcFace model key used when building det_faces embeddings in standard mode.

        With sequential input matching, run_recognize_direct uses the swapper's paired
        ArcFace model; target lookup must use the same key or similarity is meaningless
        and swap never matches.
        """
        _sequential_match_active = swap_all_match_active(control)
        if _sequential_match_active:
            _swap_name_for_arc = control.get("SwapModelSelection")
            if _swap_name_for_arc is None:
                with self.lock:
                    _swap_name_for_arc = dict(
                        self.main_window.default_parameters.data
                    ).get("SwapModelSelection", "Inswapper128")
            return self.models_processor.get_arcface_model(_swap_name_for_arc)
        return str(control["RecognitionModelSelection"])

    def _annotate_detected_gender_appearance(
        self,
        img_chw: torch.Tensor,
        faces: list[dict[str, Any]],
        control: dict,
        *,
        swap_or_edit_active: bool = True,
    ) -> None:
        """Run GenderAge on each detected face when the appearance filter is active.

        Skips entirely when neither swap nor edit is active (nothing would be
        filtered anyway) so plain detection/preview never pays for the model.
        """
        mode = gender_filter_mode(control)
        if mode == "All" or not faces or not swap_or_edit_active:
            return
        todo = [f for f in faces if "detected_gender" not in f]
        if todo:
            # The GenderAge session runs on the CPU EP, and moving the crops to host
            # memory already waits for the GPU, so wall clock alone is accurate here.
            _timing = _env_flag("VISIOMASTER_GENDER_TIMING")
            _t0 = time.perf_counter() if _timing else None

            # One batched inference per frame instead of one session run per face.
            for fface, (gender, conf) in zip(
                todo, self.models_processor.classify_faces_gender(img_chw, todo)
            ):
                fface["detected_gender"] = gender
                fface["detected_gender_confidence"] = float(conf)

            if _t0 is not None:
                _accumulate_gender_timing(
                    (time.perf_counter() - _t0) * 1000.0, len(todo)
                )

        # Report only when the outcome changes, so video playback is not spammed.
        skipped = sum(
            1
            for f in faces
            if skip_swap_for_gender_appearance_filter(
                control,
                f.get("detected_gender"),
                float(f.get("detected_gender_confidence", 0.0) or 0.0),
            )
        )
        _report_gender_filter_outcome(mode, skipped, len(faces))

    @staticmethod
    def _skip_face_for_gender_filter(fface: dict[str, Any], control: dict) -> bool:
        return skip_swap_for_gender_appearance_filter(
            control,
            fface.get("detected_gender"),
            float(fface.get("detected_gender_confidence", 0.0) or 0.0),
        )

    def _find_best_target_match(
        self,
        detected_embedding_np,
        control_global,
        target_faces_snapshot: dict | None = None,
        *,
        target_recognition_model: str | None = None,
    ):
        """Finds the best matching source face for a detected target face.

        Args:
            detected_embedding_np: ArcFace embedding of the detected face.
            control_global: Global control dict.
            target_faces_snapshot: Optional pre-snapshotted copy of target_faces dict
                taken under self.lock.  If None, falls back to reading the live dict
                (single-frame / legacy callers).
            target_recognition_model: Key for target_face.get_embedding(...). When None,
                uses the same ArcFace as standard detection (_arc_model_for_detected_embeddings).
                VR / callers that embed with RecognitionModelSelection only must pass that explicitly.
        """
        # FW-RACE-01: use the snapshot when available; otherwise fall back to live dict.
        if target_faces_snapshot is not None:
            faces_to_iterate = dict(target_faces_snapshot)
        else:
            with self.lock:
                faces_to_iterate = dict(self.main_window.target_faces)

        # FW-RACE-05: snapshot default_parameters under lock once
        with self.lock:
            default_params_dict = dict(self.main_window.default_parameters.data)

        _rec_for_match = (
            target_recognition_model
            if target_recognition_model is not None
            else self._arc_model_for_detected_embeddings(control_global)
        )
        return find_best_target_match(
            detected_embedding_np,
            self.models_processor,
            faces_to_iterate,
            self.parameters,
            cast(dict, default_params_dict),
            _rec_for_match,
        )

    def _reset_sequential_rotate_stabilizer(self) -> None:
        self.video_processor.reset_sequential_rotate_stabilizer()

    def _maybe_reset_recast_ref_for_timeline_jump(self) -> None:
        """Reset Recast driver ref on frame 0 or backward timeline jumps."""
        fn = int(self.frame_number)
        if fn < 0:
            return
        prev = self._recast_last_frame_number
        if fn == 0 or (prev >= 0 and fn < prev):
            self.frame_edits.reset_recast_driver_reference()
        self._recast_last_frame_number = fn

    def _apply_sequential_rotate_temporal_alignment(
        self,
        det_faces: list[dict],
        checked_inputs_ordered: list,
        frame_number: int,
        frame_wh: tuple[int, int],
        *,
        memory_without_tracking: bool = True,
        assignment_mode: str = "index",
        pinned_input_indices: set[int] | frozenset[int] | None = None,
    ) -> None:
        """Assign ``_rr_input_idx`` (preview / single-frame / non-feeder paths)."""
        if not checked_inputs_ordered or not det_faces:
            return
        pinned = (
            pinned_input_indices
            if pinned_input_indices is not None
            else pinned_indices_from_checked(checked_inputs_ordered)
        )
        with self.video_processor._sequential_rotate_lock:
            self.video_processor._sequential_rotate_stabilizer.apply(
                det_faces,
                checked_inputs_ordered,
                int(frame_number),
                frame_wh,
                self.video_processor._sequential_rotate_iou,
                memory_without_tracking=memory_without_tracking,
                assignment_mode=assignment_mode,
                pinned_input_indices=pinned,
            )

    def _parameters_for_input_rotate_mode(self) -> ParametersDict:
        """Face swap toggles/sliders (restorers, masks, etc.) use data_type *parameter*,
        stored in parameters[face_id] / current_widget_parameters — not in *control*.
        Match the normal swap path: ParametersDict(face_specific, defaults).
        """
        with self.lock:
            default_params = dict(self.main_window.default_parameters.data)
        sel = getattr(self.main_window, "selected_target_face_id", None)
        if sel and str(sel) in self.parameters:
            face_specific = copy_mapping_data(self.parameters[str(sel)])
        else:
            cwp = getattr(self.main_window, "current_widget_parameters", None)
            face_specific = copy_mapping_data(cwp)
        return ParametersDict(face_specific, default_params)

    def _process_single_vr_perspective_crop_multi(
        self,
        perspective_crop_torch_rgb_uint8: torch.Tensor,
        target_face_button: "widget_components.TargetFaceCardButton",
        parameters_for_face: ParametersDict,
        control_global: dict,
        kps_5_on_crop_param: np.ndarray,
        kps_all_on_crop_param: np.ndarray | None,
        swap_button_is_checked_global: bool,
        edit_button_is_checked_global: bool,
        eye_side_for_debug: str = "",
        kv_map_for_swap: Dict | None = None,
        source_latent_cache: dict[tuple[int, str], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Processes a single perspective crop extracted from a VR frame.

        Returns:
            (processed_crop, swap_mask_1x512x512_float_or_None)
            The mask is only populated when self.is_view_face_mask is True.
        """
        # VR-12: assert crop is square with the configured render size so downstream
        # swap_core assumptions hold.  Improvement F allows 512/768/1024 via UI.
        _expected_crop_size = self.VR_PERSPECTIVE_RENDER_SIZE
        assert perspective_crop_torch_rgb_uint8.shape[-2:] == (
            _expected_crop_size,
            _expected_crop_size,
        ), (
            f"VR perspective crop must be {_expected_crop_size}×{_expected_crop_size}, "
            f"got {perspective_crop_torch_rgb_uint8.shape}"
        )
        processed_crop_torch_rgb_uint8 = perspective_crop_torch_rgb_uint8.clone()
        if kps_5_on_crop_param is None or kps_5_on_crop_param.size == 0:
            return processed_crop_torch_rgb_uint8, None

        if not (swap_button_is_checked_global or edit_button_is_checked_global):
            return processed_crop_torch_rgb_uint8, None

        arcface_model_for_swap = self.models_processor.get_arcface_model(
            parameters_for_face["SwapModelSelection"]
        )
        s_e_for_swap_np = None
        if swap_button_is_checked_global:
            _vr_reaging_on = parameters_for_face.get("FaceReagingEnableToggle", False)
            _vr_aged_emb = getattr(target_face_button, "aged_input_embedding", {})
            s_e_for_swap_np = self._resolve_swap_source_embedding(
                target_face_button,
                arcface_model_for_swap,
                control_global,
                reaging_on=bool(_vr_reaging_on and _vr_aged_emb),
                aged_embedding=_vr_aged_emb
                if _vr_reaging_on and _vr_aged_emb
                else None,
            )

        t_e_for_swap_np = target_face_button.get_embedding(arcface_model_for_swap)
        dfm_model_instance_local = None
        if parameters_for_face["SwapModelSelection"] == "DeepFaceLive (DFM)":
            dfm_model_name = parameters_for_face["DFMModelSelection"]
            if dfm_model_name:
                dfm_model_instance_local = self.models_processor.load_dfm_model(
                    dfm_model_name
                )

        s_e_for_swap_core = s_e_for_swap_np if swap_button_is_checked_global else None
        vr_swap_mask_for_compare: torch.Tensor | None = None

        if (
            swap_button_is_checked_global
            and (
                s_e_for_swap_core is not None
                or (
                    parameters_for_face["SwapModelSelection"] == "DeepFaceLive (DFM)"
                    and dfm_model_instance_local is not None
                )
            )
        ) or edit_button_is_checked_global:
            source_kps = None
            if target_face_button:
                if target_face_button.assigned_input_faces:
                    first_input_id = list(
                        target_face_button.assigned_input_faces.keys()
                    )[0]
                    store = target_face_button.assigned_input_faces[first_input_id]
                    source_kps = store.get("kps_5")
                elif (
                    hasattr(target_face_button, "assigned_merged_embeddings")
                    and target_face_button.assigned_merged_embeddings
                ):
                    first_embed_id = list(
                        target_face_button.assigned_merged_embeddings.keys()
                    )[0]
                    store = target_face_button.assigned_merged_embeddings[
                        first_embed_id
                    ]
                    source_kps = store.get("kps_5")

            kps_5_on_crop_param = keypoints_adjustments(
                kps_5_on_crop_param,
                cast(dict, parameters_for_face),
                source_kps=source_kps,  # type: ignore[arg-type]
            )
            _params_for_swap_vr = self._apply_auto_mouth(
                parameters_for_face.data,  # plain dict — VR convention
                target_face_button,
                vr_crop_chw=perspective_crop_torch_rgb_uint8,  # already a focused face region
            )
            _params_for_swap_vr = iris_color.prepare_parameters(
                _params_for_swap_vr, target_face_button, self
            )
            _bs112_vr, _uf256_vr = self._swapper_source_images_if_needed(
                parameters_for_face,
                swap_button_is_checked_global,
                target_face=target_face_button,
            )
            try:
                (
                    swapped_face_512_torch_rgb_uint8,
                    comprehensive_mask_1x512x512_from_swap_core,
                    _,
                ) = self.swap_core(
                    perspective_crop_torch_rgb_uint8,
                    kps_5_on_crop_param,
                    kps=kps_all_on_crop_param,
                    s_e=s_e_for_swap_core,
                    t_e=t_e_for_swap_np,
                    parameters=_params_for_swap_vr,
                    control=control_global,
                    dfm_model_name=parameters_for_face["DFMModelSelection"],
                    is_perspective_crop=True,
                    kv_map=kv_map_for_swap,
                    source_latent_cache=source_latent_cache,
                    blendswap_source_rgb112=_bs112_vr,
                    uniface_source_rgb256=_uf256_vr,
                    face_restorer_param_bucket_id=self._face_restorer_param_bucket_id(
                        stable_object=target_face_button
                    ),
                )
            except Exception as e_swap_core:
                print(
                    f"[ERROR] Error in swap_core for VR crop {eye_side_for_debug}: {e_swap_core}"
                )
                traceback.print_exc()
                self._recover_from_swap_oom(e_swap_core)
                swapped_face_512_torch_rgb_uint8 = cast(v2.Resize, self.t512)(
                    perspective_crop_torch_rgb_uint8
                )
                comprehensive_mask_1x512x512_from_swap_core = torch.zeros(
                    (1, 512, 512),
                    dtype=torch.float32,
                    device=perspective_crop_torch_rgb_uint8.device,
                )

            tform_persp_to_512template = self.get_face_similarity_tform(
                parameters_for_face["SwapModelSelection"], kps_5_on_crop_param
            )

            # FW-PERF-5: use promoted instance-attribute transform for masks
            t512_mask = self.t512_mask
            assert t512_mask is not None, (
                "t512_mask must be initialized via set_scaling_transforms"
            )

            if (
                comprehensive_mask_1x512x512_from_swap_core is None
                or comprehensive_mask_1x512x512_from_swap_core.numel() == 0
            ):
                # Fallback mask logic
                persp_final_combined_mask_1x512x512_float_for_paste = (
                    t512_mask(self.get_border_mask(parameters_for_face.data)).float()
                    if swap_button_is_checked_global
                    else torch.zeros(
                        (1, 512, 512),
                        dtype=torch.float32,
                        device=perspective_crop_torch_rgb_uint8.device,
                    )
                )
                vr_swap_mask_for_compare = None
            else:
                # Primary path
                persp_final_combined_mask_1x512x512_float_for_paste = (
                    comprehensive_mask_1x512x512_from_swap_core.float()
                )
                vr_swap_mask_for_compare = (
                    comprehensive_mask_1x512x512_from_swap_core
                    if self.is_view_face_mask
                    else None
                )

                if parameters_for_face.get("BordermaskEnableToggle", False):
                    border_mask_128 = self.get_border_mask(parameters_for_face.data)
                    border_mask_512 = t512_mask(border_mask_128)
                    persp_final_combined_mask_1x512x512_float_for_paste *= (
                        border_mask_512
                    )

            persp_final_combined_mask_3x512x512_float_for_paste = (
                persp_final_combined_mask_1x512x512_float_for_paste.repeat(3, 1, 1)
            )
            masked_swapped_face_to_paste_float = (
                swapped_face_512_torch_rgb_uint8.float()
                * persp_final_combined_mask_3x512x512_float_for_paste
            )

            crop_h, crop_w = (
                perspective_crop_torch_rgb_uint8.shape[1],
                perspective_crop_torch_rgb_uint8.shape[2],
            )
            _, source_grid_normalized_xy_persp = get_grid_for_pasting(
                tform_persp_to_512template,
                crop_h,
                crop_w,
                512,
                512,
                perspective_crop_torch_rgb_uint8.device,
            )
            # Bug 5 fix: use align_corners=True to match the E2P/P2E projection convention.
            # Previously align_corners=False introduced a sub-pixel shift (~0.2% for 512px)
            # at the face-paste step, causing slight misalignment at crop boundaries.
            pasted_face_on_persp_float = torch.nn.functional.grid_sample(
                masked_swapped_face_to_paste_float.unsqueeze(0),
                source_grid_normalized_xy_persp,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).squeeze(0)
            transformed_mask_on_persp_float = torch.nn.functional.grid_sample(
                persp_final_combined_mask_3x512x512_float_for_paste.unsqueeze(0),
                source_grid_normalized_xy_persp,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).squeeze(0)
            blended_persp_crop_float = (
                pasted_face_on_persp_float
                + perspective_crop_torch_rgb_uint8.float()
                * (1.0 - transformed_mask_on_persp_float)
            )
            processed_crop_torch_rgb_uint8 = torch.clamp(
                blended_persp_crop_float, 0, 255
            ).byte()

            if edit_button_is_checked_global:
                _, _, kps_all_for_editor_list = self.models_processor.run_detect(
                    processed_crop_torch_rgb_uint8,
                    control_global["DetectorModelSelection"],
                    max_num=1,
                    score=control_global["DetectorScoreSlider"] / 100.0,
                    input_size=(
                        processed_crop_torch_rgb_uint8.shape[1],
                        processed_crop_torch_rgb_uint8.shape[2],
                    ),
                    use_landmark_detection=True,
                    landmark_detect_mode="203",
                    landmark_score=control_global["LandmarkDetectScoreSlider"] / 100.0,
                    from_points=True,
                    rotation_angles=[0],
                    use_mean_eyes=control_global.get("LandmarkMeanEyesToggle", False),
                )
                kps_all_for_editor_on_crop = (
                    kps_all_for_editor_list[0]
                    if len(kps_all_for_editor_list) > 0
                    else None
                )
                if (
                    kps_all_for_editor_on_crop is not None
                    and kps_all_for_editor_on_crop.size > 0
                ):
                    processed_crop_torch_rgb_uint8 = (
                        self.frame_edits.swap_edit_face_core(
                            processed_crop_torch_rgb_uint8,
                            processed_crop_torch_rgb_uint8,
                            parameters_for_face.data,
                            control_global,
                        )
                    )
                    if any(
                        parameters_for_face.get(f, False)
                        for f in (
                            "FaceMakeupEnableToggle",
                            "HairMakeupEnableToggle",
                            "EyeBrowsMakeupEnableToggle",
                            "LipsMakeupEnableToggle",
                        )
                    ):
                        assert (
                            kps_all_on_crop_param is not None
                        )  # guarded by outer landmark check
                        processed_crop_torch_rgb_uint8 = (
                            self.frame_edits.swap_edit_face_core_makeup(
                                processed_crop_torch_rgb_uint8,
                                kps_all_on_crop_param,
                                parameters_for_face.data,
                                control_global,
                            )
                        )

        return processed_crop_torch_rgb_uint8, vr_swap_mask_for_compare

    def process_frame(self, control: dict, stop_event: threading.Event):
        """
        Routing method:
        - Checks inputs.
        - Sets up transforms.
        - Dispatches to either VR180 or Standard processing logic.
        - Applies common global enhancers.
        """
        # Check 1: At the very beginning
        if stop_event.is_set():
            assert self.frame is not None
            self._pipeline_profile_merged = None
            self._feeder_chw_tensor = None
            return self._original_frame_bgr(self.frame)

        frame_rgb = self.frame
        assert frame_rgb is not None, "frame must be set before processing"

        self._swap_core_stage_accum.clear()
        self._dynamic_side_mask_cache.clear()
        self._antiflicker_face_boxes = None
        self._pipeline_profile_inswapper_px_set = set()
        self._pipeline_profile_inswapper_auto_any = False
        # Cleared every frame: the sync preview worker is reused, so a stale value
        # would aim lip-sync at wherever the face was on the previous frame.
        self._detected_bboxes = None
        self._detected_kpss = None
        self._detected_kpss_5 = None

        if (
            self.is_pool_worker
            and self.video_processor.file_type == "video"
            and self.frame_number > 0
        ):
            self.video_processor.maybe_note_scene_cut_for_arcface(
                frame_rgb,
                self.frame_number,
                control,
            )

        _vr_on = bool(control.get("VR180ModeEnableToggle", False))

        # FW-PERF-07: standard-path scaling only. VR uses _process_frame_vr180's own
        # _vr_scaling_keys / set_scaling_transforms — skip this dict compare when VR
        # is off so non-VR sessions never pay for VR-irrelevant work.
        if not _vr_on:
            _scaling_keys = {
                k: control.get(k)
                for k in (
                    "get_cropped_face_kpsTypeSelection",
                    "original_face_128_384TypeSelection",
                    "original_face_512TypeSelection",
                    "UntransformTypeSelection",
                    "ScalebackFrameTypeSelection",
                    "expression_faceeditor_t256TypeSelection",
                    "expression_faceeditor_backTypeSelection",
                    "block_shiftTypeSelection",
                    "AntialiasTypeSelection",
                )
            }
            if self._last_scaling_control != _scaling_keys:
                self.set_scaling_transforms(control)
                self._last_scaling_control = _scaling_keys

        _collect = _pipeline_profile_collect_enabled(self.main_window)
        _cuda_stage_sync = _pipeline_profile_cuda_sync(self.main_window)
        perf_stages = _PerfStageCollector(_cuda_stage_sync) if _collect else None

        # Prepare the base tensor: reuse feeder CHW upload when sequential detect already H2D'd.
        _dev = self.models_processor.get_effective_torch_device()
        _handoff = self._feeder_chw_tensor
        self._feeder_chw_tensor = None
        _reuse = (
            _handoff is not None
            and not _vr_on
            and os.environ.get("VISIOMASTER_DISABLE_FEEDER_CHW_REUSE", "")
            .strip()
            .lower()
            not in ("1", "true", "yes", "on")
        )
        if isinstance(frame_rgb, GpuFrame):
            # A copy: swaps are painted on it, and the original is still needed.
            processed_tensor_rgb_uint8 = frame_rgb.copy_tensor(_dev)
        elif _reuse:
            processed_tensor_rgb_uint8 = _handoff
            if not processed_tensor_rgb_uint8.is_contiguous():
                processed_tensor_rgb_uint8 = processed_tensor_rgb_uint8.contiguous()
            if (
                self.worker_stream is not None
                and processed_tensor_rgb_uint8.device.type == "cuda"
            ):
                _fcs = getattr(self.video_processor, "_feeder_cuda_stream", None)
                if _fcs is not None:
                    self.worker_stream.wait_stream(_fcs)
        else:
            processed_tensor_rgb_uint8 = rgb_hwc_uint8_numpy_to_torch_chw(
                frame_rgb, _dev
            )
        if perf_stages is not None:
            perf_stages.mark("prep_scaling_h2d")

        # --- ROUTING LOGIC ---
        if _vr_on:
            processed_tensor_rgb_uint8 = self._process_frame_vr180(
                processed_tensor_rgb_uint8,
                frame_rgb.rgb() if isinstance(frame_rgb, GpuFrame) else frame_rgb,
                control,
                stop_event,
            )
            if perf_stages is not None:
                perf_stages.mark("vr180")
        else:
            processed_tensor_rgb_uint8 = self._process_frame_standard(
                processed_tensor_rgb_uint8, control, stop_event, perf_stages=perf_stages
            )

        # --- Common Post-Processing (Enhancers, etc.) ---
        compare_mode_active = self.is_view_face_mask or self.is_view_face_compare

        if control["FrameEnhancerEnableToggle"] and not compare_mode_active:
            # Check 5: Before final heavy operation
            if stop_event.is_set():
                self._pipeline_profile_merged = None
                if self.worker_stream is not None:
                    cuda_sync.blocking_stream_sync(self.worker_stream)
                return self._original_frame_bgr(frame_rgb)

            processed_tensor_rgb_uint8 = self._enhance_frame_maybe_offloaded(
                processed_tensor_rgb_uint8, control=control
            )
        if perf_stages is not None:
            perf_stages.mark("frame_enhancer")

        final_img_np_rgb_uint8 = self._hwc_rgb_uint8_from_chw_tensor(
            processed_tensor_rgb_uint8
        )
        if perf_stages is not None:
            perf_stages.mark("d2h_numpy")

        if not final_img_np_rgb_uint8.flags["C_CONTIGUOUS"]:
            final_img_np_rgb_uint8 = np.ascontiguousarray(final_img_np_rgb_uint8)

        if perf_stages is not None:
            pl = perf_stages.to_payload()
            if _env_flag("VISIOMASTER_PERF_STAGES"):
                total = pl["total_ms"]
                parts = " ".join(f"{n}={ms:.2f}" for n, ms in pl["stages"])
                print(
                    f"[PERF-STAGES] frame={self.frame_number} worker={self.name} "
                    f"{parts}ms total={total:.2f}ms",
                    flush=True,
                )
            self._pipeline_profile_merged = self._build_merged_pipeline_profile(pl)
        else:
            self._pipeline_profile_merged = None

        # A new array: the RGB one is this worker's buffer for the next frame too.
        final_bgr = rgb_uint8_to_bgr_contiguous(final_img_np_rgb_uint8)
        if os.environ.get("VISOFUSION_MUSETALK_DEBUG", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            self._trace_musetalk_hook(control, final_bgr)
        if self._musetalk_runs_after_swap(control):
            # Hybrid only makes sense once the pre-swap pass has placed the mouth, so
            # partial alpha re-sharpens the same pose.
            hybrid_after = self._musetalk_order(control) == "hybrid"
            final_bgr = self._musetalk_apply_bgr(
                final_bgr, control, hybrid_after=hybrid_after
            )
        if control.get("PipelineUpscalerEnableToggle") and not compare_mode_active:
            if stop_event.is_set():
                return final_bgr
            final_bgr = self._pipeline_upscaler_apply_bgr(final_bgr, control)
        return final_bgr

    @timed("Upscaler")
    def _pipeline_upscaler_apply_bgr(self, bgr: np.ndarray, control: dict) -> np.ndarray:
        """Last-stage FlashVSR / SeedVR2. Never raises; returns ``bgr`` unchanged on failure."""
        try:
            from app.processors.pytorch_extras.pipeline_upscaler.scale import (
                pipeline_upscaler_is_post_record,
            )

            if pipeline_upscaler_is_post_record(control):
                return bgr
            engine = getattr(self.models_processor, "pipeline_upscaler_engine", None)
            if engine is None or not getattr(engine, "is_loaded", False):
                if not getattr(self, "_pipeline_upscaler_gone_logged", False):
                    print(
                        "[WARN] Pipeline upscaler is enabled but the engine is not loaded. "
                        "Toggle it off and on again (weights download on first use)."
                    )
                    self._pipeline_upscaler_gone_logged = True
                return bgr
            self._pipeline_upscaler_gone_logged = False
            with shared_model_run():
                return engine.apply_bgr(bgr, control, frame_number=self.frame_number)
        except Exception as e:
            if not getattr(self, "_pipeline_upscaler_err_logged", False):
                print(f"[WARN] Pipeline upscaler frame hook failed: {e}")
                self._pipeline_upscaler_err_logged = True
            return bgr

    @timed("Lip Sync")
    def _musetalk_apply_bgr(
        self,
        bgr: np.ndarray,
        control: dict,
        *,
        hybrid_after: bool = False,
        bboxes=None,
        landmarks=None,
        kpss_5=None,
        face_index: int | None = None,
    ) -> np.ndarray:
        """Run lip-sync over a BGR frame. Never raises; returns it unchanged on any
        failure, so a broken engine costs the mouth and nothing else.

        ``hybrid_after`` marks the second, light pass of the hybrid order: it only
        re-sharpens the mouth the pre-swap pass already placed, at a partial alpha,
        so it needs face parsing to stay confined to the mouth. Without parsing it
        would repaint the whole jaw and undo the swap's identity, so it stands down.

        Optional ``bboxes`` / ``landmarks`` / ``kpss_5`` / ``face_index`` override the
        worker's frame-level detections. VR180 uses that to drive each perspective
        crop with crop-local geometry (equirect boxes would be wrong).
        """
        try:
            if hybrid_after and not self._musetalk_mouth_only_available(control):
                return bgr
            engine = getattr(self.models_processor, "musetalk_engine", None)
            if engine is None:
                # clear_gpu_memory() drops the engine while the toggle stays on,
                # so without this the feature dies without saying a word.
                if not getattr(self, "_musetalk_gone_logged", False):
                    print(
                        "[WARN] MuseTalk is enabled but the engine was released "
                        "(VRAM clear or provider/GPU switch). Toggle lip-sync off "
                        "and on again to reload it."
                    )
                    self._musetalk_gone_logged = True
                return bgr
            self._musetalk_gone_logged = False
            if not engine.is_ready_for_frame():
                engine.log_not_ready_once()
                return bgr
            if landmarks is None and kpss_5 is None:
                mt_dense, mt_five = self._musetalk_landmarks()
            else:
                mt_dense, mt_five = landmarks, kpss_5
            # Preview keeps a soft timeout so a stuck batcher cannot freeze scrubbing.
            # Long recordings / segment export must wait: dropping lip-sync mid-frame
            # leaves permanent holes in the file, while stop_event still cancels fast.
            vp = self.video_processor
            recording = bool(
                getattr(vp, "recording", False)
                or getattr(vp, "is_processing_segments", False)
            )
            apply_kwargs = {
                "landmarks": mt_dense
                if control.get("MuseTalkLandmarkCropToggle", True)
                else None,
                "kpss_5": mt_five,
                "extra_margin": int(control.get("MuseTalkExtraMarginSlider", 10) or 10),
                "face_index": int(
                    face_index
                    if face_index is not None
                    else (control.get("MuseTalkFaceIndexSlider", 0) or 0)
                ),
                "mask_options": self._musetalk_mask_options(
                    control, hybrid_after=hybrid_after
                ),
                "parse_labels": self._musetalk_parse_labels
                if control.get("MuseTalkFaceParsingToggle", True)
                else None,
                "restore_crop": self._musetalk_restore_crop(control)
                if control.get("MuseTalkRestoreMouthToggle", False)
                else None,
                "cancel_event": self.stop_event,
            }
            if recording:
                apply_kwargs["request_timeout_s"] = None
            use_bboxes = bboxes if bboxes is not None else self._musetalk_bboxes()
            with shared_model_run():
                return engine.apply_frame_bgr(
                    bgr,
                    self.frame_number,
                    use_bboxes,
                    **apply_kwargs,
                )
        except Exception as e_mt:
            if not getattr(self, "_musetalk_frame_err_logged", False):
                print(f"[WARN] MuseTalk frame hook failed: {e_mt}")
                self._musetalk_frame_err_logged = True
            return bgr

    def _musetalk_apply_vr_crop(
        self,
        crop_chw_rgb_uint8: torch.Tensor,
        control: dict,
        *,
        kps_5_on_crop: np.ndarray | None,
        kps_all_on_crop: np.ndarray | None,
    ) -> torch.Tensor:
        """Lip-sync one VR180 perspective crop (after swap, before P2E stitch).

        MuseTalk is trained on perspective faces. Driving it from equirectangular
        boxes paints nothing useful (and historically skipped with ``no_bbox``
        because the feeder never detects under VR180). Each eye's E2P crop already
        has landmarks in crop space — the same geometry swap uses — so lip-sync
        here, then stitch.
        """
        if not self._musetalk_should_apply(control):
            return crop_chw_rgb_uint8
        try:
            h = int(crop_chw_rgb_uint8.shape[-2])
            w = int(crop_chw_rgb_uint8.shape[-1])
            # Same 2.5% inset the VR landmark path uses as a dummy detector box.
            pad = max(1, int(min(h, w) * 0.025))
            bbox = np.array([pad, pad, w - pad, h - pad], dtype=np.float32)
            dense = None
            if kps_all_on_crop is not None and len(kps_all_on_crop) > 0:
                dense = [np.asarray(kps_all_on_crop)]
            five = None
            if kps_5_on_crop is not None and len(kps_5_on_crop) > 0:
                five = [np.asarray(kps_5_on_crop)]
            rgb = self._hwc_rgb_uint8_from_chw_tensor(crop_chw_rgb_uint8)
            bgr = np.ascontiguousarray(rgb[:, :, ::-1])
            out = self._musetalk_apply_bgr(
                bgr,
                control,
                bboxes=[bbox],
                landmarks=dense,
                kpss_5=five,
                face_index=0,
            )
            if out is bgr or not isinstance(out, np.ndarray) or out.shape != bgr.shape:
                return crop_chw_rgb_uint8
            return rgb_hwc_uint8_numpy_to_torch_chw(
                np.ascontiguousarray(out[:, :, ::-1]),
                crop_chw_rgb_uint8.device,
            )
        except Exception as e:
            if not getattr(self, "_musetalk_vr_err_logged", False):
                print(f"[WARN] MuseTalk VR crop lip-sync failed, skipping it: {e}")
                self._musetalk_vr_err_logged = True
            return crop_chw_rgb_uint8

    def _musetalk_apply_before_swap(
        self, img_chw_rgb_uint8: torch.Tensor, control: dict
    ) -> torch.Tensor:
        """Lip-sync the frame the swapper is about to read.

        MuseTalk cannot be made to keep a face's own lip shape: the lower half is
        masked out of its input and the shape comes from an audio-driven prior, so
        whatever it paints last is what you see. Running it *before* the swap makes
        it a driver instead: it supplies the mouth pose, and the swapper then
        imposes the source identity over the whole face, mouth included. The
        restorer and enhancers also get to run on the generated mouth afterwards.

        Costs a round trip to host memory, since the swap works on GPU tensors and
        lip-sync on BGR arrays. Small next to the UNet, and only when enabled.
        """
        if not self._musetalk_should_apply(control):
            return img_chw_rgb_uint8
        if self._musetalk_order(control) not in ("before", "hybrid"):
            return img_chw_rgb_uint8
        try:
            rgb = self._hwc_rgb_uint8_from_chw_tensor(img_chw_rgb_uint8)
            # Reverses the channel stride, so this is already a copy: the pinned
            # buffer behind ``rgb`` is reused and must not be handed on.
            bgr = np.ascontiguousarray(rgb[:, :, ::-1])
            out = self._musetalk_apply_bgr(bgr, control)
            if out is bgr or not isinstance(out, np.ndarray) or out.shape != bgr.shape:
                return img_chw_rgb_uint8
            return rgb_hwc_uint8_numpy_to_torch_chw(
                np.ascontiguousarray(out[:, :, ::-1]),
                img_chw_rgb_uint8.device,
            )
        except Exception as e:
            if not getattr(self, "_musetalk_preswap_err_logged", False):
                print(f"[WARN] MuseTalk pre-swap lip-sync failed, skipping it: {e}")
                self._musetalk_preswap_err_logged = True
            return img_chw_rgb_uint8

    @staticmethod
    def _musetalk_order(control: dict) -> str:
        """``"before"``, ``"after"`` or ``"hybrid"``. Old workspaces have no key.

        Hybrid runs both passes: the pre-swap one places the mouth so the swap keeps
        identity, the post-swap one lightly re-sharpens the same pose that the swap
        flattened. The default is "before", the safest for identity.
        """
        choice = str(control.get("MuseTalkPipelineOrderSelection", "") or "").lower()
        if choice.startswith("after"):
            return "after"
        if "hybrid" in choice or "both" in choice:
            return "hybrid"
        return "before"

    @staticmethod
    def _musetalk_mouth_only_available(control: dict) -> bool:
        """Whether the mouth-only mask can be built, which needs both toggles.

        The hybrid after-pass depends on it: confined to the mouth it re-sharpens
        without touching identity, but the moment it falls back to the jaw mask it
        repaints the whole lower face at full strength and the swap's identity is
        gone. So it must be able to prove the tight mask is available first.
        """
        return bool(control.get("MuseTalkMouthOnlyToggle", True)) and bool(
            control.get("MuseTalkFaceParsingToggle", True)
        )

    def _musetalk_runs_after_swap(self, control: dict) -> bool:
        """Whether the equirect/full-frame post-swap hook owns this frame.

        VR180 applies lip-sync on each perspective crop inside
        ``_process_frame_vr180`` (after swap, before P2E stitch). Running again
        here on the stitched equirect would lack crop-local landmarks and either
        skip (``no_bbox``) or paint a geometrically wrong mouth.
        """
        if not self._musetalk_should_apply(control):
            return False
        if control.get("VR180ModeEnableToggle", False):
            return False
        return self._musetalk_order(control) in ("after", "hybrid")

    @staticmethod
    def _musetalk_should_apply(control: dict) -> bool:
        """Whether this frame should pass through MuseTalk.

        Bypass is deliberately separate from the enable toggle: it skips only
        the frame hook, leaving the engine weights and prepared audio resident
        for instant A/B comparison on the same paused frame.
        """
        return bool(control.get("MuseTalkEnableToggle")) and not bool(
            control.get("MuseTalkBypassToggle", False)
        )

    def _musetalk_parse_labels(self, rgb: np.ndarray):
        """Segment a crop with the same BiSeNet weights upstream MuseTalk uses.

        ``FaceParsingBiSeNet18`` is the yakhyo resnet18 checkpoint the reference
        implementation ships, and ``_faceparser_labels`` normalises identically,
        so the CelebAMask class ids line up with what the reference mask expects.
        The backbone is pinned rather than read from the user's face-parser
        setting: ResNet34 is a different checkpoint and this mask is calibrated
        against BiSeNet's output.
        """
        face_masks = getattr(self.models_processor, "face_masks", None)
        if face_masks is None:
            return None
        square = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
        tensor = (
            torch.from_numpy(np.ascontiguousarray(square))
            .to(self.models_processor.get_effective_torch_device())
            .permute(2, 0, 1)
        )
        labels = face_masks._faceparser_labels(
            tensor, {"FaceParserBackboneSelection": "BiSeNet-18"}
        )
        return labels.detach().cpu().numpy()

    _RESTORER_FIDELITY_DEFAULT = 0.9

    def _restorer_fidelity_in_use(self) -> float:
        """The fidelity weight the swap's restorer is already running with.

        CodeFormer's CUDA graph is cached against this value, so passing a
        different one for the mouth makes every frame invalidate the graph the
        swap just built and rebuild it — which rebuilds it back on the next face,
        flashing the build dialog nonstop. Matching the value keeps one graph.
        """
        for bucket in (self.parameters or {}).values():
            if isinstance(bucket, dict) and "FaceFidelityWeightDecimalSlider" in bucket:
                try:
                    return float(bucket["FaceFidelityWeightDecimalSlider"])
                except (TypeError, ValueError):
                    break
        return self._RESTORER_FIDELITY_DEFAULT

    def _musetalk_restore_crop(self, control: dict):
        """A callback that runs the app's face restorer over the generated mouth.

        MuseTalk caps the mouth at 256px and returns it soft; the restorer adds
        back the missing high frequencies (the official project's own advice for
        the resolution limit). We reuse ``apply_facerestorer`` in its no-realign
        ('Original') mode because the crop is not FFHQ-aligned, then alpha-blend
        the result so the user can dial the sharpening down. Returns ``None`` when
        no restorer is available so the engine simply skips the step.
        """
        mp = self.models_processor
        if not hasattr(mp, "apply_facerestorer"):
            return None
        restorer_type = str(
            control.get("MuseTalkRestoreMouthModelSelection", "GFPGAN-v1.4")
            or "GFPGAN-v1.4"
        )
        raw = control.get("MuseTalkRestoreMouthStrengthSlider", 60)
        try:
            strength = 60.0 if raw is None or raw == "" else float(raw)
        except (TypeError, ValueError):
            strength = 60.0
        alpha = max(0.0, min(1.0, strength / 100.0))
        if alpha <= 0.0:
            return None
        fidelity = self._restorer_fidelity_in_use()
        device = mp.get_effective_torch_device()

        def restore(recon_bgr: np.ndarray) -> np.ndarray:
            if recon_bgr is None or recon_bgr.size == 0:
                return recon_bgr
            side = int(recon_bgr.shape[0])
            # The restorer works in RGB CHW, 0-255, like the swap path feeds it,
            # and in 'Original' mode it does not resize: GFPGAN and friends assume
            # the 512 crop the swap produces, so the 256 mouth has to be upscaled.
            rgb = cv2.cvtColor(recon_bgr, cv2.COLOR_BGR2RGB)
            if side != 512:
                rgb = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LANCZOS4)
            t = (
                torch.from_numpy(np.ascontiguousarray(rgb))
                .permute(2, 0, 1)
                .float()
                .to(device)
            )
            # Trailing None is target_kps: unused in 'Original' mode, but the
            # ModelsProcessor wrapper takes it positionally.
            out = mp.apply_facerestorer(
                t, "Original", restorer_type, 0, fidelity, 1.0, None
            )
            if out is None:
                return recon_bgr
            o = out.unsqueeze(0) if out.dim() == 3 else out
            o = torch.nn.functional.interpolate(
                o, size=(side, side), mode="bilinear", align_corners=False
            ).squeeze(0)
            arr = o.clamp(0.0, 255.0).permute(1, 2, 0).to(torch.uint8).cpu().numpy()
            restored_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            return cv2.addWeighted(restored_bgr, alpha, recon_bgr, 1.0 - alpha, 0.0)

        return restore

    @staticmethod
    def _first_non_empty(*candidates):
        """First candidate that actually holds something, ignoring empty arrays."""
        for c in candidates:
            try:
                if c is not None and len(c) > 0:
                    return c
            except TypeError:
                continue
        return None

    def _musetalk_bboxes(self):
        """Faces for lip-sync, from whichever stage actually ran detection.

        The feeder fills ``precomputed_bboxes`` during playback; a paused preview
        detects inside the standard path instead and leaves it empty.
        """
        return self._first_non_empty(self.precomputed_bboxes, self._detected_bboxes)

    def _musetalk_landmarks(self):
        """Dense landmarks and the 5-point set, for MuseTalk's crop convention.

        Prefer the primary feeder densos (``precomputed_kpss``) over ``kpss_203``:
        MuseTalk forces the UI to 68 (or 106 with fast landmarks, which the
        framing re-indexes to 68) and ``landmark_crop_bbox`` needs the exact
        iBUG-68 bridge. Preferring 203 when LP/editor also ran produced a
        203-point crop with an approximated bridge.
        """
        dense = self._first_non_empty(
            self.precomputed_kpss, self.precomputed_kpss_203, self._detected_kpss
        )
        five = self._first_non_empty(self.precomputed_kpss_5, self._detected_kpss_5)
        return dense, five

    @staticmethod
    def _musetalk_mask_options(control: dict, *, hybrid_after: bool = False) -> dict:
        """Blend geometry and strength from the sliders, as mask fractions.

        Sliders carry percentages because that is what reads well in the UI, while
        the mask works in fractions of the crop. ``hybrid_after`` is the light
        second pass of the hybrid order: it forces the mouth-only mask and drops its
        opacity to the hybrid slider, so it re-sharpens the swap's flattened mouth
        without repainting over the identity the swap just restored.
        """

        def pct(key: str, default: float) -> float:
            try:
                return float(control.get(key, default) or default) / 100.0
            except (TypeError, ValueError):
                return default / 100.0

        def px(key: str, default: int) -> int:
            try:
                return int(control.get(key, default) or default)
            except (TypeError, ValueError):
                return default

        # Chroma correction only runs when its toggle is on; a zero strength is the
        # off signal the engine understands, so the whole feature is a no-op then.
        lip_color = (
            pct("MuseTalkLipColorStrengthSlider", 70.0)
            if control.get("MuseTalkLipColorToggle", True)
            else 0.0
        )

        return {
            "strength": pct("MuseTalkBlendStrengthSlider", 100.0),
            # Repaint only where the mouth is or ends up, at full opacity. Anything
            # wider or more transparent leaves the original mouth and chin showing
            # through the generated ones. Needs face parsing for both masks. The
            # hybrid after-pass is confined to it unconditionally: without it the
            # pass would repaint the jaw and undo the swap.
            "mouth_only": hybrid_after
            or (
                bool(control.get("MuseTalkMouthOnlyToggle", True))
                and bool(control.get("MuseTalkFaceParsingToggle", True))
            ),
            # The pre-swap pass and the after-only order paint the mouth at full
            # opacity; only the hybrid after-pass steps it down, safely, because its
            # input already holds the pose so both mouths line up.
            "mouth_alpha": pct("MuseTalkHybridAfterStrengthSlider", 40.0)
            if hybrid_after
            else 1.0,
            "mouth_padding": px("MuseTalkMouthPaddingSlider", 6),
            # Upstream's bbox_shift: where the model's repaint boundary sits, in rows
            # of the 256 crop. Positive opens the mouth more, negative keeps identity.
            "bbox_shift": px("MuseTalkBboxShiftSlider", 0),
            # Parsed mask (upstream's own knobs).
            "upper_boundary_ratio": pct("MuseTalkRepaintTopSlider", 50.0),
            "left_cheek_width": px("MuseTalkCheekWidthSlider", 90),
            "right_cheek_width": px("MuseTalkCheekWidthSlider", 90),
            # Chroma transfer that recovers the real lip colour (needs face parsing).
            "lip_color_strength": lip_color,
            # Geometric fallback, used only when face parsing is unavailable.
            "radius_x": pct("MuseTalkMouthWidthSlider", 42.0),
            "radius_y": pct("MuseTalkMouthHeightSlider", 30.0),
            "centre_y": pct("MuseTalkMouthCentreSlider", 64.0),
        }

    def _trace_musetalk_hook(self, control: dict, final_bgr) -> None:
        """Report the lip-sync hook's inputs every 25 frames. Never raises.

        Traced outside the toggle check on purpose: the worker sees a snapshot of
        ``control``, so "the toggle never arrived" and "the engine refused the
        frame" look identical from the outside and need telling apart.
        """
        try:
            self._musetalk_trace_n = getattr(self, "_musetalk_trace_n", 0) + 1
            if self._musetalk_trace_n % 25 != 1:
                return
            engine = getattr(self.models_processor, "musetalk_engine", None)
            bboxes = self._musetalk_bboxes()
            feeder = self.precomputed_bboxes
            source = "feeder" if feeder is not None and len(feeder) else "local"
            n_bboxes = 0 if bboxes is None else len(bboxes)
            mt_dense, _ = self._musetalk_landmarks()
            try:
                _lm_n = 0 if mt_dense is None else len(np.asarray(mt_dense[0]))
            except (TypeError, IndexError, ValueError):
                _lm_n = 0
            first = ""
            if n_bboxes:
                try:
                    first = " first_bbox=" + ",".join(
                        f"{float(v):.0f}" for v in list(bboxes[0])[:4]
                    )
                except Exception:
                    first = " first_bbox=?"
            print(
                f"[MUSETALK-TRACE] frame={self.frame_number} "
                f"toggle_key_present={'MuseTalkEnableToggle' in control} "
                f"toggle={control.get('MuseTalkEnableToggle')!r} "
                f"engine={engine is not None} "
                f"loaded={getattr(engine, 'is_loaded', None)} "
                f"has_audio={getattr(engine, 'has_audio', None)} "
                f"bboxes={n_bboxes} src={source}{first} "
                f"landmarks={_lm_n} "
                f"shape={getattr(final_bgr, 'shape', None)}",
                flush=True,
            )
        except Exception as e:
            print(f"[MUSETALK-TRACE] trace failed: {e}")

    def _build_merged_pipeline_profile(
        self, worker_payload: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        fd = self._feeder_perf_from_task
        if not fd and not worker_payload:
            return None
        stages = list(worker_payload["stages"]) if worker_payload else []
        total = float(worker_payload["total_ms"]) if worker_payload else 0.0
        fd_dict = dict(fd) if fd else {}
        feeder_total = 0.0
        for _k, _v in fd_dict.items():
            try:
                feeder_total += float(_v)
            except (TypeError, ValueError):
                pass
        q_depth, q_max = 0, 0
        fq = getattr(self.video_processor, "frame_queue", None)
        if fq is not None:
            try:
                q_depth = fq.qsize()
                q_max = int(fq.maxsize)
            except (TypeError, ValueError, AttributeError):
                pass
        acc = getattr(self, "_swap_core_stage_accum", None) or {}
        if acc:
            for sk in sorted(acc.keys()):
                stages.append((sk, float(acc[sk])))

        # Feeder ∑ (instrumented) + worker wall from outer perf collector (avoids double-count
        # when swap sub-stages sc_* are listed alongside std_swap_edit).
        frame_total_attributed_ms = feeder_total + total

        out: dict[str, Any] = {
            "feeder": fd_dict,
            "worker": stages,
            "worker_total_ms": total,
            "feeder_total_ms": feeder_total,
            "frame_total_attributed_ms": frame_total_attributed_ms,
            "worker_thread": self.name,
            "frame_number": int(self.frame_number),
            "frame_queue_depth_at_emit": q_depth,
            "frame_queue_max": q_max,
        }
        px_set = getattr(self, "_pipeline_profile_inswapper_px_set", None)
        if isinstance(px_set, set) and px_set:
            out["inswapper_profile_face_px_list"] = sorted(int(x) for x in px_set)
            out["inswapper_profile_auto_resolution"] = bool(
                getattr(self, "_pipeline_profile_inswapper_auto_any", False)
            )
        return out

    @staticmethod
    def _swapper_res_auto_enabled(parameters: dict) -> bool:
        return parameters.get("SwapperResSelection") == "Auto"

    def _pre_swap_shaping_requested(self, parameters: dict) -> bool:
        return bool(
            parameters.get("FaceShapingEnableToggle", False)
            and parameters.get("FaceShapingPreSwapToggle", False)
            and self.local_control_state_from_feeder.get("edit_enabled", True)
        )

    def _shape_original_faces_before_swap(
        self,
        original_faces: tuple,
        tform,
        kps_5: np.ndarray,
        parameters: dict,
        only_256: bool,
    ) -> tuple[tuple, bool]:
        """Deform the aligned target crops before the swapper sees them.

        Returns the (possibly unchanged) resolution tuple and whether shaping ran.
        When it runs, callers must drop precomputed 203-point crop landmarks so
        expression models re-detect on the deformed contour.
        """
        if not self._pre_swap_shaping_requested(parameters):
            return original_faces, False
        face_512 = original_faces[0]
        m_ref = np.asarray(tform.params, dtype=np.float32)[0:2]
        ones = np.ones((np.asarray(kps_5).shape[0], 1), dtype=np.float32)
        kps_ref = np.hstack([np.asarray(kps_5, dtype=np.float32), ones]) @ m_ref.T
        shaped = self.frame_edits.apply_face_shaping_gpu(face_512, kps_ref, parameters)
        assert self.t256 is not None
        face_256 = self.t256(shaped)
        if only_256:
            return (shaped, shaped, face_256, face_256), True
        assert self.t384 is not None and self.t128 is not None
        return (shaped, self.t384(shaped), face_256, self.t128(face_256)), True

    def _apply_face_shaping_if_enabled(
        self,
        swap: torch.Tensor,
        kps_ref: np.ndarray,
        parameters: dict,
        stage: str,
        *,
        pre_swap_applied: bool = False,
    ) -> torch.Tensor:
        if pre_swap_applied:
            return swap
        if (
            parameters.get("FaceShapingEnableToggle", False)
            and self.local_control_state_from_feeder.get("edit_enabled", True)
            and parameters.get("FaceEditorBeforeTypeSelection", "Beginning") == stage
        ):
            # Restorers can hand back uint8. The paste affine also uses grid_sample,
            # which rejects Byte on CUDA, so keep the post-swap crop in float.
            if not swap.is_floating_point():
                swap = swap.float()
            return self.frame_edits.apply_face_shaping_gpu(swap, kps_ref, parameters)
        return swap

    def _note_pipeline_profile_inswapper_dim(
        self, dim: int, parameters: dict | Any
    ) -> None:
        """Record Inswapper128 face-tile side length(s) for pipeline profile overlay."""
        if not _pipeline_profile_collect_enabled(self.main_window):
            return
        try:
            d = int(dim)
        except (TypeError, ValueError):
            return
        if d < 1 or d > 4:
            return
        px = d * 128
        s = getattr(self, "_pipeline_profile_inswapper_px_set", None)
        if not isinstance(s, set):
            s = set()
            self._pipeline_profile_inswapper_px_set = s
        s.add(px)
        try:
            auto = self._swapper_res_auto_enabled(parameters)
        except (KeyError, TypeError):
            auto = False
        self._pipeline_profile_inswapper_auto_any = (
            bool(getattr(self, "_pipeline_profile_inswapper_auto_any", False)) or auto
        )

    def _merge_swap_core_perf_stages_from_collector(
        self, coll: _PerfStageCollector | None
    ) -> None:
        if coll is None:
            return
        pl = coll.to_payload()
        acc = self._swap_core_stage_accum
        for n, ms in pl.get("stages", []):
            acc[n] = acc.get(n, 0.0) + float(ms)

    # ------------------------------------------------------------------
    # VR180 helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _rodrigues_np(axis_angle: np.ndarray) -> np.ndarray:
        """Compute a 3×3 rotation matrix from an axis-angle vector (Rodrigues formula).
        Pure numpy — no cv2 dependency needed for the VR bbox projection helper."""
        angle = float(np.linalg.norm(axis_angle))
        if angle < 1e-10:
            return np.eye(3, dtype=np.float64)
        k = axis_angle / angle
        K = np.array(
            [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
            dtype=np.float64,
        )
        return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)

    @staticmethod
    def _project_crop_bbox_to_equirect(
        bbox_crop: np.ndarray,
        theta: float,
        phi: float,
        fov: float,
        crop_size: int,
        geometry: VRGeometry,
        is_left_eye: bool | None,
    ) -> "np.ndarray | None":
        """Project a crop-space bounding box back to frame pixel coordinates.

        Samples 9 points (4 corners + 4 edge midpoints + centre) through the same
        forward rotation used by E2P, then takes the axis-aligned bounding box of
        the projected points.

        Returns (x1, y1, x2, y2) float32 in frame pixel space, or None if the
        resulting box is degenerate (<2 px on either side).
        """
        y_axis = np.array([0.0, 1.0, 0.0], np.float64)
        z_axis = np.array([0.0, 0.0, 1.0], np.float64)
        # Same longitude convention as E2P: frame-level for equirectangular,
        # eye-relative for a fisheye.
        rot_theta = geometry.rotation_theta(theta, is_left_eye)
        R1 = FrameWorker._rodrigues_np(z_axis * math.radians(rot_theta))
        R2 = FrameWorker._rodrigues_np(np.dot(R1, y_axis) * math.radians(-phi))
        R = R2 @ R1

        w_len = math.tan(math.radians(fov / 2.0))

        x1_c, y1_c, x2_c, y2_c = (
            float(bbox_crop[0]),
            float(bbox_crop[1]),
            float(bbox_crop[2]),
            float(bbox_crop[3]),
        )
        mx_c = (x1_c + x2_c) / 2.0
        my_c = (y1_c + y2_c) / 2.0

        sample_pts = [
            (x1_c, y1_c),
            (mx_c, y1_c),
            (x2_c, y1_c),
            (x1_c, my_c),
            (mx_c, my_c),
            (x2_c, my_c),
            (x1_c, y2_c),
            (mx_c, y2_c),
            (x2_c, y2_c),
        ]

        rays: np.ndarray = np.empty((len(sample_pts), 3), dtype=np.float32)
        for i, (u, v) in enumerate(sample_pts):
            px_norm = 2.0 * u / (crop_size - 1) - 1.0
            py_norm = 2.0 * v / (crop_size - 1) - 1.0
            d = np.array([1.0, w_len * px_norm, -w_len * py_norm], np.float64)
            rays[i] = R @ (d / np.linalg.norm(d))

        # Reuse the shared projection so the tiled detector's bboxes land exactly
        # where the crop was actually sampled from.
        x_px_t, y_px_t = rays_to_frame_pixels(
            torch.from_numpy(rays), geometry, is_left_eye
        )
        x_pxs = x_px_t.numpy()
        y_pxs = y_px_t.numpy()

        eq_w, eq_h = geometry.frame_width, geometry.frame_height
        x1_eq = float(np.clip(x_pxs.min(), 0.0, eq_w - 1))
        y1_eq = float(np.clip(y_pxs.min(), 0.0, eq_h - 1))
        x2_eq = float(np.clip(x_pxs.max(), 0.0, eq_w - 1))
        y2_eq = float(np.clip(y_pxs.max(), 0.0, eq_h - 1))

        if x2_eq - x1_eq < 2.0 or y2_eq - y1_eq < 2.0:
            return None
        return np.array([x1_eq, y1_eq, x2_eq, y2_eq], dtype=np.float32)

    def _detect_faces_vr_tiled(
        self,
        equirect_converter: Any,
        control: dict,
        geometry: VRGeometry,
        crop_size: int,
        stop_event: threading.Event | None = None,
    ) -> list:
        """Detect faces in a grid of undistorted perspective crops.

        Catches faces that are invisible to the frame-domain detector because
        of projection distortion (high elevation, near an eye's edge, or very
        large near-camera faces).

        Returns a list of float32 numpy arrays, each (4,) or (5,) in frame pixel
        coordinates.
        """
        tile_fov = 90.0
        # The grid is derived from the geometry so it sweeps exactly the sphere the
        # frame actually covers, rather than a hardcoded full 360°×180°.
        tile_grid = geometry.tile_grid(tile_fov_deg=tile_fov)
        det_score = control["DetectorScoreSlider"] / 100.0
        found: list = []

        for theta, phi in tile_grid:
            if stop_event is not None and stop_event.is_set():
                break
            is_left_eye = geometry.eye_of_theta(theta)
            tile_crop = equirect_converter.get_perspective_crop(
                tile_fov, theta, phi, crop_size, crop_size, is_left_eye=is_left_eye
            )
            if tile_crop is None or tile_crop.numel() == 0:
                continue

            bboxes_tile, _, _ = self.models_processor.run_detect(
                tile_crop,
                control["DetectorModelSelection"],
                max_num=control["MaxFacesToDetectSlider"],
                score=det_score,
                input_size=detector_input_size_from_control(control),
                use_landmark_detection=False,
                landmark_detect_mode=control["LandmarkDetectModelSelection"],
                landmark_score=control["LandmarkDetectScoreSlider"] / 100.0,
                from_points=False,
                rotation_angles=[0],
                use_mean_eyes=False,
                previous_detections=None,
                # Most tiles are empty: a padded second pass would double the sweep.
                large_face_pad_fallback=False,
            )

            if not isinstance(bboxes_tile, np.ndarray):
                bboxes_tile = np.array(bboxes_tile)
            if bboxes_tile.ndim == 1 and bboxes_tile.shape[0] in (4, 5):
                bboxes_tile = bboxes_tile.reshape(1, -1)
            if bboxes_tile.ndim != 2 or bboxes_tile.shape[0] == 0:
                continue

            for bbox_tile in bboxes_tile:
                eq_bbox = self._project_crop_bbox_to_equirect(
                    bbox_tile[:4],
                    theta,
                    phi,
                    tile_fov,
                    crop_size,
                    geometry,
                    is_left_eye,
                )
                if eq_bbox is None:
                    continue
                if bboxes_tile.shape[1] >= 5:
                    found.append(
                        np.append(eq_bbox, float(bbox_tile[4])).astype(np.float32)
                    )
                else:
                    found.append(eq_bbox)

        return found

    def _process_frame_vr180(
        self,
        original_equirect_tensor_for_vr: torch.Tensor,
        img_numpy_rgb_uint8: np.ndarray,
        control: dict,
        stop_event: threading.Event,
    ) -> torch.Tensor:
        """
        Handles the specific logic for VR180/360 frames:
        - Equirectangular detection
        - Perspective cropping
        - Processing per crop
        - Stitching back
        """
        from app.helpers.vr_utils import EquirectangularConverter, PerspectiveConverter

        # FW-RACE-02: read from snapshotted feeder state instead of live Qt button
        swap_button_is_checked_global = self.main_window.swapfacesButton.isChecked()
        edit_button_is_checked_global = self.main_window.editFacesButton.isChecked()

        # How this frame's pixels map to directions: eye layout, storage projection
        # and per-eye coverage.  Everything downstream asks the geometry rather than
        # assuming the VR180 360°×180° special case.
        geometry = VRGeometry.from_control(
            control,
            frame_height=img_numpy_rgb_uint8.shape[0],
            frame_width=img_numpy_rgb_uint8.shape[1],
        )

        # VR-08: cache the EquirectangularConverter instance at worker level.
        # When the geometry is unchanged (common for video), reuse the cached
        # instance and update its image data in-place to avoid redundant Python-side
        # object allocation.
        if self._vr_converter is None or self._vr_geometry != geometry:
            self._vr_converter = EquirectangularConverter(
                img_numpy_rgb_uint8,
                device=self.models_processor.get_effective_torch_device(),
                geometry=geometry,
            )
            self._vr_geometry = geometry
        else:
            # VR-MEM-01: update in-place to avoid new GPU allocation per frame.
            self._vr_converter.equirect_tensor_cxhxw_rgb_uint8.copy_(
                torch.from_numpy(img_numpy_rgb_uint8).permute(2, 0, 1)
            )
            # VR-PERF-11: invalidate the per-frame float cache so GetPerspective
            # recomputes it once from the fresh uint8 data (instead of 24+ times).
            self._vr_converter.e2p_instance._img_float = None
        equirect_converter = self._vr_converter
        assert equirect_converter is not None, (
            "VR converter must be initialized before use"
        )

        # VR-11: always use rotation_angles=[0] in VR mode — non-zero angles produce
        # geometrically invalid spherical coordinates.
        vr_rotation_angles = [0]

        # Improvement F: read perspective crop resolution from UI (512/768/1024).
        self.VR_PERSPECTIVE_RENDER_SIZE = int(
            control.get("VR180CropResolutionSelection", "512")
        )
        # VR-15: ensure scaling transforms are set for this resolution.
        # FW-PERF-07b: mirror the standard-path dirty-check so set_scaling_transforms
        # is not called on every VR frame when settings have not changed.
        _vr_scaling_keys = {
            k: control.get(k)
            for k in (
                "get_cropped_face_kpsTypeSelection",
                "original_face_128_384TypeSelection",
                "original_face_512TypeSelection",
                "UntransformTypeSelection",
                "ScalebackFrameTypeSelection",
                "expression_faceeditor_t256TypeSelection",
                "expression_faceeditor_backTypeSelection",
                "block_shiftTypeSelection",
                "AntialiasTypeSelection",
            )
        }
        _vr_scaling_keys["VR180CropResolutionSelection"] = (
            self.VR_PERSPECTIVE_RENDER_SIZE
        )
        if self._last_vr_scaling_control != _vr_scaling_keys:
            self.set_scaling_transforms(control)
            self._last_vr_scaling_control = _vr_scaling_keys

        # Detection interval / previous-detections setup (mirrors standard-mode logic).
        _vr_detection_interval = int(control.get("FaceDetectionIntervalSlider", 1))
        _previous_faces_vr: list | None = None
        with self.lock:
            _last_detected_vr = self.last_detected_faces_vr
            _last_frame_no_vr = self.last_processed_frame_number_vr
        if (
            len(_last_detected_vr) > 0
            and not self.video_processor.frame_reaches_multiple(
                self.frame_number, _vr_detection_interval
            )
            and self.frame_number == _last_frame_no_vr + 1
        ):
            _previous_faces_vr = _last_detected_vr

        # Improvement D: in Both-Eyes mode, detect on each eye-half separately.
        # A standard VR180 SBS equirect is 2:1 (W=2H), so each half is square (H×H).
        # Detecting on each 1:1 half gives the detector 4× more pixels per face vs
        # letterboxing the full 2:1 equirect to 512×256.
        _eq_h = geometry.frame_height
        _eq_w = geometry.frame_width
        _is_both_eyes = geometry.both_eyes
        _aspect = _eq_w / max(_eq_h, 1)
        _do_per_eye_detect = _is_both_eyes and _aspect >= 1.8

        _det_score = control["DetectorScoreSlider"] / 100.0
        _det_mode = control["DetectorModelSelection"]
        _det_max = control["MaxFacesToDetectSlider"]
        _lm_mode = control["LandmarkDetectModelSelection"]
        _lm_score = control["LandmarkDetectScoreSlider"] / 100.0
        _use_mean_eyes = control.get("LandmarkMeanEyesToggle", False)
        _det_input_size = detector_input_size_from_control(control)

        def _run_det(tensor, prev_dets=None, bypass_bytetrack=False):
            return self.models_processor.run_detect(
                tensor,
                _det_mode,
                max_num=_det_max,
                score=_det_score,
                input_size=_det_input_size,
                use_landmark_detection=False,
                landmark_detect_mode=_lm_mode,
                landmark_score=_lm_score,
                from_points=False,
                rotation_angles=vr_rotation_angles,
                use_mean_eyes=_use_mean_eyes,
                previous_detections=prev_dets,
                bypass_bytetrack=bypass_bytetrack,
            )

        def _norm_bboxes(arr):
            if not isinstance(arr, np.ndarray):
                arr = np.array(arr)
            if arr.ndim == 1 and arr.shape[0] in (4, 5):
                arr = arr.reshape(1, -1)
            return arr

        if _do_per_eye_detect:
            _half_w = original_equirect_tensor_for_vr.shape[2] // 2
            _left_tensor = original_equirect_tensor_for_vr[:, :, :_half_w]
            _right_tensor = original_equirect_tensor_for_vr[:, :, _half_w:]

            # Split previous_detections into per-eye coordinate spaces
            _prev_left: list | None = None
            _prev_right: list | None = None
            if _previous_faces_vr is not None:
                _prev_left = [
                    f
                    for f in _previous_faces_vr
                    if (f["bbox"][0] + f["bbox"][2]) / 2.0 < _half_w
                ]
                _prev_right = [
                    {
                        "bbox": [
                            f["bbox"][0] - _half_w,
                            f["bbox"][1],
                            f["bbox"][2] - _half_w,
                            f["bbox"][3],
                        ],
                        "score": f.get("score", 1.0),
                    }
                    for f in _previous_faces_vr
                    if (f["bbox"][0] + f["bbox"][2]) / 2.0 >= _half_w
                ]

            # bypass_bytetrack=True: per-eye detection uses half-width coordinate spaces,
            # which would corrupt the tracker's Kalman state if ByteTrack ran on both halves.
            # Simple fallback tracking (via previous_detections) handles the interval skip.
            _bboxes_left = _norm_bboxes(
                _run_det(_left_tensor, _prev_left, bypass_bytetrack=True)[0]
            )
            _bboxes_right = _norm_bboxes(
                _run_det(_right_tensor, _prev_right, bypass_bytetrack=True)[0]
            )

            # Offset right-half x-coordinates into full-equirect space
            if _bboxes_right.ndim == 2 and _bboxes_right.shape[0] > 0:
                _bboxes_right = _bboxes_right.copy()
                _bboxes_right[:, 0] += _half_w
                _bboxes_right[:, 2] += _half_w

            _pieces = []
            if _bboxes_left.ndim == 2 and _bboxes_left.shape[0] > 0:
                _pieces.append(_bboxes_left)
            if _bboxes_right.ndim == 2 and _bboxes_right.shape[0] > 0:
                _pieces.append(_bboxes_right)
            bboxes_eq_np = np.vstack(_pieces) if _pieces else np.array([])
        else:
            # Single Eye or non-2:1 equirect — detect on the full frame as before.
            # Use the standard (512, 512) input size — TRT engines are compiled for this shape.
            bboxes_eq_np = _norm_bboxes(
                _run_det(original_equirect_tensor_for_vr, _previous_faces_vr)[0]
            )

        if not isinstance(bboxes_eq_np, np.ndarray):
            bboxes_eq_np = np.array(bboxes_eq_np)

        # FW-ROBUST-07: reshape 1-D bbox (e.g. single face returned as shape (4,) or (5,))
        if bboxes_eq_np.ndim == 1 and bboxes_eq_np.shape[0] in (4, 5):
            bboxes_eq_np = bboxes_eq_np.reshape(1, -1)

        # Improvement A: tiled perspective detection — catch faces missed by equirect
        # detection (distorted at high elevation, near ±180° seam, or large near-camera faces).
        # Guard: only run on detection keyframes (same interval as equirect detection) to avoid
        # running 24 full inference passes every frame, which causes major slowdowns.
        _is_detection_keyframe = (
            _vr_detection_interval <= 1
            or self.video_processor.frame_reaches_multiple(
                self.frame_number, _vr_detection_interval
            )
        )
        if control.get("VR180TileDetectionToggle", False) and _is_detection_keyframe:
            _tile_bboxes = self._detect_faces_vr_tiled(
                equirect_converter,
                control,
                geometry,
                self.VR_PERSPECTIVE_RENDER_SIZE,
                stop_event=stop_event,
            )
            if _tile_bboxes:
                _tile_arr = np.array(_tile_bboxes, dtype=np.float32)
                if _tile_arr.ndim == 1 and _tile_arr.shape[0] in (4, 5):
                    _tile_arr = _tile_arr.reshape(1, -1)
                if _tile_arr.ndim == 2 and _tile_arr.shape[0] > 0:
                    _dev = self.models_processor.get_effective_torch_device()
                    _tile_boxes_t = torch.from_numpy(
                        _tile_arr[:, :4].astype(np.float32)
                    ).to(_dev)

                    # Step 1 — intra-tile NMS: the same face is often detected by
                    # multiple overlapping tiles (90° FOV with 60° spacing gives 30°
                    # of overlap).  Run a tight NMS to merge these near-duplicates
                    # before comparing against the equirect detections.
                    if _tile_arr.shape[0] > 1:
                        _t_scores = (
                            torch.from_numpy(_tile_arr[:, 4].astype(np.float32))
                            .to(_dev)
                            .clamp(min=1e-6)
                            if _tile_arr.shape[1] >= 5
                            else (
                                (_tile_boxes_t[:, 2] - _tile_boxes_t[:, 0])
                                * (_tile_boxes_t[:, 3] - _tile_boxes_t[:, 1])
                            ).clamp(min=0.0)
                        )
                        _t_keep = torchvision.ops.nms(
                            _tile_boxes_t, _t_scores, iou_threshold=0.3
                        )
                        _tile_arr = _tile_arr[_t_keep.cpu().numpy()]
                        _tile_boxes_t = torch.from_numpy(
                            _tile_arr[:, :4].astype(np.float32)
                        ).to(_dev)

                    # Step 2 — suppress tile detections that already have a
                    # corresponding equirect detection.  If a tile bbox overlaps any
                    # equirect bbox by IoU ≥ 0.3, it represents the same face and
                    # adding it would cause double-processing (two swaps stitched on
                    # top of each other → artifacts, wrong size, colour shift).
                    # Only genuinely NEW detections (IoU < 0.3 with all equirect
                    # bboxes) are merged into the candidate list.
                    if bboxes_eq_np.ndim == 2 and bboxes_eq_np.shape[0] > 0:
                        _eq_boxes_t = torch.from_numpy(
                            bboxes_eq_np[:, :4].astype(np.float32)
                        ).to(_dev)
                        # pairwise IoU matrix: shape (N_tile, N_equirect)
                        _iou_tile_vs_eq = torchvision.ops.box_iou(
                            _tile_boxes_t, _eq_boxes_t
                        )
                        _novel_mask = (
                            (_iou_tile_vs_eq.max(dim=1).values < 0.3).cpu().numpy()
                        )
                        _novel_tile = _tile_arr[_novel_mask]
                        if _novel_tile.shape[0] > 0:
                            # Pad score column with 0.9 default where missing
                            _n_cols = max(bboxes_eq_np.shape[1], _novel_tile.shape[1])
                            if bboxes_eq_np.shape[1] < _n_cols:
                                bboxes_eq_np = np.hstack(
                                    [
                                        bboxes_eq_np,
                                        np.full(
                                            (
                                                bboxes_eq_np.shape[0],
                                                _n_cols - bboxes_eq_np.shape[1],
                                            ),
                                            0.9,
                                            dtype=np.float32,
                                        ),
                                    ]
                                )
                            if _novel_tile.shape[1] < _n_cols:
                                _novel_tile = np.hstack(
                                    [
                                        _novel_tile,
                                        np.full(
                                            (
                                                _novel_tile.shape[0],
                                                _n_cols - _novel_tile.shape[1],
                                            ),
                                            0.9,
                                            dtype=np.float32,
                                        ),
                                    ]
                                )
                            bboxes_eq_np = np.vstack([bboxes_eq_np, _novel_tile])
                    else:
                        # No equirect detections at all — use all (intra-NMS'd) tile bboxes
                        bboxes_eq_np = _tile_arr

        # VR-03 / Bug 2 fix: IoU-NMS using detector confidence score when available,
        # falling back to bbox area only when scores are not present.
        if bboxes_eq_np.ndim == 2 and bboxes_eq_np.shape[0] > 1:
            _boxes_t = torch.from_numpy(bboxes_eq_np[:, :4].astype(np.float32)).to(
                self.models_processor.get_effective_torch_device()
            )
            if bboxes_eq_np.shape[1] >= 5:
                # Use detector confidence score — keeps the highest-confidence detection
                _scores_t = (
                    torch.from_numpy(bboxes_eq_np[:, 4].astype(np.float32))
                    .to(self.models_processor.get_effective_torch_device())
                    .clamp(min=1e-6)
                )
            else:
                # Fall back to area when no confidence score column is present
                _scores_t = (
                    (_boxes_t[:, 2] - _boxes_t[:, 0])
                    * (_boxes_t[:, 3] - _boxes_t[:, 1])
                ).clamp(min=0.0)
            _keep = torchvision.ops.nms(_boxes_t, _scores_t, iou_threshold=0.5)
            bboxes_eq_np = bboxes_eq_np[_keep.cpu().numpy()]

        # Update VR tracking state for the next frame. Done here — post-NMS so the
        # stored bboxes are clean, pre-VR-MIRROR so synthetic bboxes are not tracked.
        _vr_state_for_next: list = (
            [
                {"bbox": row[:4], "score": float(row[4]) if len(row) >= 5 else 1.0}
                for row in bboxes_eq_np
            ]
            if bboxes_eq_np.ndim == 2 and bboxes_eq_np.shape[0] > 0
            else []
        )
        with self.lock:
            self.last_detected_faces_vr = _vr_state_for_next
            self.last_processed_frame_number_vr = self.frame_number

        if len(bboxes_eq_np) == 0:
            return original_equirect_tensor_for_vr

        # VR-MIRROR: in Both-Eyes mode, if a face is detected on one eye side but not
        # the other, synthesize a mirrored bbox on the missing side using the same
        # relative position and size. This prevents one-eye-only swaps when the detector
        # fires on one half but not the other due to marginal confidence or rendering
        # differences between the two stereo views.
        # Only applies to Both-Eyes mode (not to a single-view frame).
        if geometry.both_eyes and bboxes_eq_np.ndim == 2 and bboxes_eq_np.shape[0] > 0:
            _half_w = float(geometry.eye_width)
            _cx = (bboxes_eq_np[:, 0] + bboxes_eq_np[:, 2]) / 2.0
            _is_left = _cx < _half_w
            _mirrored_bboxes: list[np.ndarray] = []
            for _i in range(len(bboxes_eq_np)):
                _b = bboxes_eq_np[_i]
                _tol = max(_b[2] - _b[0], _b[3] - _b[1]) * 0.5
                if _is_left[_i]:
                    _mx1, _mx2 = _b[0] + _half_w, _b[2] + _half_w
                    _other_mask = ~_is_left
                else:
                    _mx1, _mx2 = _b[0] - _half_w, _b[2] - _half_w
                    _other_mask = _is_left
                _mcx = (_mx1 + _mx2) / 2.0
                _mcy = (_b[1] + _b[3]) / 2.0
                _found = False
                for _j in np.where(_other_mask)[0]:
                    _ocx = (bboxes_eq_np[_j, 0] + bboxes_eq_np[_j, 2]) / 2.0
                    _ocy = (bboxes_eq_np[_j, 1] + bboxes_eq_np[_j, 3]) / 2.0
                    if abs(_ocx - _mcx) < _tol and abs(_ocy - _mcy) < _tol:
                        _found = True
                        break
                if not _found:
                    _mb = _b.copy()
                    _mb[0] = _mx1
                    _mb[2] = _mx2
                    _mirrored_bboxes.append(_mb)
            if _mirrored_bboxes:
                bboxes_eq_np = np.vstack([bboxes_eq_np, np.array(_mirrored_bboxes)])

        # VR-07: use list of namedtuple-style tuples instead of a string-keyed dict
        # to avoid string allocation for each face and simplify downstream iteration
        processed_perspective_crops_details = []  # each entry: (is_left_eye, tensor, theta, phi, fov)
        analyzed_faces_for_vr = []
        # Crops for detected faces that had no matching target — shown as-is in compare/mask mode
        unmatched_compare_crops: list[torch.Tensor] = []
        compare_mode_vr_early = self.is_view_face_mask or self.is_view_face_compare

        # Phase 1: extract all perspective crops and run landmark detection.
        # Failures are kept (kps_on_crop=None) so Phase 2 can attempt to fill them
        # from the partner eye view before discarding.
        _crop_landmark_results: list[dict] = []
        for bbox_eq_single in bboxes_eq_np:
            if stop_event.is_set():
                break

            theta, phi = equirect_converter.calculate_theta_phi_from_bbox(
                bbox_eq_single
            )
            _is_left_eye = geometry.eye_of_pixel(
                (float(bbox_eq_single[0]) + float(bbox_eq_single[2])) / 2.0
            )
            # None = the frame holds a single view, so there is no side to name.
            original_eye_side = (
                "single" if _is_left_eye is None else ("L" if _is_left_eye else "R")
            )

            # VR-13: use renamed VR_FOV_SCALE_FACTOR (was VR_DYNAMIC_FOV_PADDING_FACTOR)
            # The angular size (including the equirectangular latitude-compression
            # correction, which a fisheye does not need) is computed by the geometry.
            angular_width_deg, angular_height_deg = geometry.bbox_angular_size_deg(
                bbox_eq_single, phi
            )
            # Improvement C: use VR180MaxFOVSlider instead of the previous hard-cap of
            # 100°.  Near-camera faces can subtend >100° and were being clipped.
            _vr_max_fov = float(control.get("VR180MaxFOVSlider", 120))
            dynamic_fov_for_crop = float(
                np.clip(
                    max(angular_width_deg, angular_height_deg)
                    * self.VR_FOV_SCALE_FACTOR,
                    15.0,
                    _vr_max_fov,
                )
            )

            face_crop_tensor = equirect_converter.get_perspective_crop(
                dynamic_fov_for_crop,
                theta,
                phi,
                self.VR_PERSPECTIVE_RENDER_SIZE,
                self.VR_PERSPECTIVE_RENDER_SIZE,
                is_left_eye=_is_left_eye,
            )
            if face_crop_tensor is None or face_crop_tensor.numel() == 0:
                continue

            # Landmark detection on the crop
            crop_size = self.VR_PERSPECTIVE_RENDER_SIZE
            padding = int(crop_size * 0.025)
            dummy_bbox_on_crop = np.array(
                [padding, padding, crop_size - padding, crop_size - padding]
            )

            kpss_5_crop_list, kpss_crop_list, _ = (
                self.models_processor.run_detect_landmark(
                    img=face_crop_tensor,
                    bbox=dummy_bbox_on_crop,
                    det_kpss=[],
                    detect_mode=control["LandmarkDetectModelSelection"],
                    score=control["LandmarkDetectScoreSlider"] / 100.0,
                    from_points=False,
                    use_mean_eyes=control.get("LandmarkMeanEyesToggle", False),
                )
            )

            kpss_5_crop = [kpss_5_crop_list] if len(kpss_5_crop_list) > 0 else []
            kpss_crop = [kpss_crop_list] if len(kpss_crop_list) > 0 else []

            # FW-BUG-07: fixed check — kpss_crop is a list not ndarray; use truthiness
            landmark_ok = (
                isinstance(kpss_5_crop, np.ndarray)
                and kpss_5_crop.shape[0] > 0
                or isinstance(kpss_5_crop, list)
                and len(kpss_5_crop) > 0
            )
            _crop_landmark_results.append(
                {
                    "theta": theta,
                    "phi": phi,
                    "original_eye_side": original_eye_side,
                    "is_left_eye": _is_left_eye,
                    "face_crop_tensor": face_crop_tensor,
                    "fov_used_for_crop": dynamic_fov_for_crop,
                    "kps_on_crop": kpss_5_crop[0] if landmark_ok else None,
                    "kps_all_on_crop": (
                        kpss_crop[0] if (landmark_ok and kpss_crop) else None
                    ),
                }
            )

        # Improvement I / VR-LANDMARK-MIRROR:
        # Step 1: for faces that failed landmark detection, retry with a reduced
        # score threshold (half of user setting) before falling back to stereo copy.
        # This avoids importing wrong-eye keypoints when the face is clearly present
        # in the crop but the detector is marginally below threshold.
        _lm_score_orig = control["LandmarkDetectScoreSlider"] / 100.0
        _lm_score_retry = max(0.05, _lm_score_orig * 0.5)
        _lm_detect_mode = control["LandmarkDetectModelSelection"]
        _lm_use_mean = control.get("LandmarkMeanEyesToggle", False)
        for _fd in _crop_landmark_results:
            if _fd["kps_on_crop"] is not None:
                continue
            _cs = _fd["face_crop_tensor"].shape[-1]
            _pad = int(_cs * 0.025)
            _dummy_bb = np.array([_pad, _pad, _cs - _pad, _cs - _pad])
            _r5, _rall, _ = self.models_processor.run_detect_landmark(
                img=_fd["face_crop_tensor"],
                bbox=_dummy_bb,
                det_kpss=[],
                detect_mode=_lm_detect_mode,
                score=_lm_score_retry,
                from_points=False,
                use_mean_eyes=_lm_use_mean,
            )
            if len(_r5) > 0:
                _fd["kps_on_crop"] = _r5
                _fd["kps_all_on_crop"] = _rall if len(_rall) > 0 else None

        # Step 2: VR-LANDMARK-MIRROR — if a face crop still has no landmarks but the
        # partner eye view (same face, other stereo half) succeeded, reuse those
        # keypoints as a last resort.  Both eyes look the same way, so the partner
        # sits at the identical eye-relative angle — one coverage width away in
        # frame-level theta (180° on standard VR180).
        if geometry.both_eyes:
            _kps_cache: dict[tuple[float, float], tuple] = {}
            for _fd in _crop_landmark_results:
                if _fd["kps_on_crop"] is not None:
                    _kps_cache[(_fd["theta"], _fd["phi"])] = (
                        _fd["kps_on_crop"],
                        _fd["kps_all_on_crop"],
                    )
            for _fd in _crop_landmark_results:
                if _fd["kps_on_crop"] is None:
                    _mir_theta = geometry.partner_theta(
                        _fd["theta"], _fd["is_left_eye"]
                    )
                    for (_ct, _cp), _ckps in _kps_cache.items():
                        if abs(_ct - _mir_theta) < 1.0 and abs(_cp - _fd["phi"]) < 0.5:
                            _fd["kps_on_crop"], _fd["kps_all_on_crop"] = _ckps
                            break

        # Phase 2: recognition and target matching (batched ArcFace when possible).
        _vr_recognize_rows: list[dict[str, Any]] = []
        for _fd in _crop_landmark_results:
            if stop_event.is_set():
                break

            if _fd["kps_on_crop"] is None:
                print(
                    f"[VR] Skipping face at theta={_fd['theta']:.1f}° phi={_fd['phi']:.1f}° "
                    f"({_fd['original_eye_side']}) — landmark detection failed."
                )
                del _fd["face_crop_tensor"]
                continue

            _vr_recognize_rows.append(_fd)

        _rec_sim_vr = str("Auto")
        _rec_model_vr = str(control["RecognitionModelSelection"])
        _arcface_batch_vr = control.get("ArcFaceBatchInferenceToggle", True)
        _emb_by_idx: list[np.ndarray | None] = [None] * len(_vr_recognize_rows)

        if _vr_recognize_rows:
            _batch_ok_vr = False
            if _arcface_batch_vr:
                _imgs_vr = [r["face_crop_tensor"] for r in _vr_recognize_rows]
                _kps_vr = [r["kps_on_crop"] for r in _vr_recognize_rows]
                with nvtx_range("VisoMaster/worker/vr_arcface_batch"):
                    _batched_vr = self.models_processor.run_recognize_direct_batch(
                        _imgs_vr,
                        _kps_vr,
                        _rec_sim_vr,
                        _rec_model_vr,
                    )
                if _batched_vr is not None and len(_batched_vr) == len(
                    _vr_recognize_rows
                ):
                    _batch_ok_vr = all(x is not None for x in _batched_vr)
                    if _batch_ok_vr:
                        _emb_by_idx = list(_batched_vr)
            if not _batch_ok_vr:
                for _i, _fd in enumerate(_vr_recognize_rows):
                    if stop_event.is_set():
                        break
                    if _emb_by_idx[_i] is not None:
                        continue
                    _e, _ = self.models_processor.run_recognize_direct(
                        _fd["face_crop_tensor"],
                        _fd["kps_on_crop"],
                        _rec_sim_vr,
                        _rec_model_vr,
                    )
                    _emb_by_idx[_i] = _e

        for _i, _fd in enumerate(_vr_recognize_rows):
            if stop_event.is_set():
                break
            face_emb_crop = _emb_by_idx[_i]
            kps_on_crop = _fd["kps_on_crop"]
            kps_all_on_crop = _fd["kps_all_on_crop"]
            face_crop_tensor = _fd["face_crop_tensor"]
            theta = _fd["theta"]
            phi = _fd["phi"]
            original_eye_side = _fd["original_eye_side"]
            dynamic_fov_for_crop = _fd["fov_used_for_crop"]

            best_target_button_vr, best_params_for_target_vr, _ = (
                self._find_best_target_match(
                    face_emb_crop,
                    control,
                    target_recognition_model=_rec_model_vr,
                )
            )

            if best_target_button_vr:
                _vr_gender_probe = {
                    "bbox": None,
                    "kps_5": kps_on_crop,
                    "track_id": -1,
                }
                if gender_filter_mode(control) != "All":
                    self._annotate_detected_gender_appearance(
                        face_crop_tensor, [_vr_gender_probe], control
                    )
                    if self._skip_face_for_gender_filter(_vr_gender_probe, control):
                        if compare_mode_vr_early:
                            unmatched_compare_crops.append(face_crop_tensor)
                        else:
                            del face_crop_tensor
                        continue

                denoiser_on = (
                    control.get("DenoiserUNetEnableBeforeRestorersToggle", False)
                    or control.get("DenoiserAfterFirstRestorerToggle", False)
                    or control.get("DenoiserAfterRestorersToggle", False)
                )
                if (
                    denoiser_on
                    and best_target_button_vr.assigned_kv_map is None
                    and best_target_button_vr.assigned_input_faces
                ):
                    with self.models_processor.model_lock:
                        if best_target_button_vr.assigned_kv_map is None:
                            best_target_button_vr.calculate_assigned_input_embedding()

                analyzed_faces_for_vr.append(
                    {
                        "theta": theta,
                        "phi": phi,
                        "original_eye_side": original_eye_side,
                        "is_left_eye": _fd["is_left_eye"],
                        "face_crop_tensor": face_crop_tensor,
                        "kps_on_crop": kps_on_crop,
                        "kps_all_on_crop": kps_all_on_crop,
                        "target_button": best_target_button_vr,
                        "params": best_params_for_target_vr,
                        "fov_used_for_crop": dynamic_fov_for_crop,
                    }
                )
            else:
                if compare_mode_vr_early:
                    unmatched_compare_crops.append(face_crop_tensor)
                else:
                    del face_crop_tensor

        # Process collected faces
        compare_mode_active_vr = self.is_view_face_mask or self.is_view_face_compare
        vr_compare_crops: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
        ] = []
        # Include unmatched detected faces in compare view (original shown on both sides, no mask)
        for _unmatched in unmatched_compare_crops:
            vr_compare_crops.append((_unmatched, _unmatched, None))

        _vr_source_latent_cache: dict[tuple[int, str], torch.Tensor] = {}
        for item_data in analyzed_faces_for_vr:
            original_crop_for_compare = (
                item_data["face_crop_tensor"].clone()
                if compare_mode_active_vr
                else None
            )
            if swap_button_is_checked_global or edit_button_is_checked_global:
                processed_crop_for_stitching, vr_crop_swap_mask = (
                    self._process_single_vr_perspective_crop_multi(
                        item_data["face_crop_tensor"],
                        item_data["target_button"],
                        item_data["params"],
                        control,
                        kps_5_on_crop_param=item_data["kps_on_crop"],
                        kps_all_on_crop_param=item_data["kps_all_on_crop"],
                        swap_button_is_checked_global=swap_button_is_checked_global,
                        edit_button_is_checked_global=edit_button_is_checked_global,
                        eye_side_for_debug=item_data["original_eye_side"],
                        kv_map_for_swap=(
                            getattr(item_data["target_button"], "aged_kv_map", None)
                            if item_data["params"].get("FaceReagingEnableToggle", False)
                            and getattr(item_data["target_button"], "aged_kv_map", None)
                            is not None
                            else item_data["target_button"].assigned_kv_map
                        ),
                        source_latent_cache=_vr_source_latent_cache,
                    )
                )
            else:
                processed_crop_for_stitching = item_data["face_crop_tensor"]
                vr_crop_swap_mask = None

            # Lip-sync on the perspective crop (not the stitched equirect). Same
            # landmarks the swap used; order is always after-swap / before-stitch.
            processed_crop_for_stitching = self._musetalk_apply_vr_crop(
                processed_crop_for_stitching,
                control,
                kps_5_on_crop=item_data["kps_on_crop"],
                kps_all_on_crop=item_data["kps_all_on_crop"],
            )

            if compare_mode_active_vr and original_crop_for_compare is not None:
                vr_compare_crops.append(
                    (
                        original_crop_for_compare,
                        processed_crop_for_stitching,
                        vr_crop_swap_mask,
                    )
                )

            # VR-07: append (is_left_eye, tensor, theta, phi, fov) tuple instead of dict entry
            processed_perspective_crops_details.append(
                (
                    item_data["is_left_eye"],
                    processed_crop_for_stitching,
                    item_data["theta"],
                    item_data["phi"],
                    item_data["fov_used_for_crop"],
                )
            )
            del item_data["face_crop_tensor"]

        # Stitch back
        # FW-PERF-12: skip PerspectiveConverter instantiation when there are no crops to stitch
        if not processed_perspective_crops_details:
            _result_no_stitch = original_equirect_tensor_for_vr
            _det_faces_eq = [{"bbox": row[:4]} for row in bboxes_eq_np]
            if control.get("ShowAllDetectedFacesBBoxToggle", False) and _det_faces_eq:
                _result_no_stitch = draw_bounding_boxes_on_detected_faces(
                    _result_no_stitch, _det_faces_eq
                )
            if control.get("ShowByteTrackBBoxToggle", False) and _det_faces_eq:
                _result_no_stitch = draw_bounding_boxes_on_detected_faces(
                    _result_no_stitch, _det_faces_eq, color_rgb=[255, 165, 0]
                )
            return _result_no_stitch

        final_equirect_torch_cxhxw_rgb_uint8 = original_equirect_tensor_for_vr.clone()

        # Improvement K: cache PerspectiveConverter across frames (like E2P converter).
        # PerspectiveConverter only uses img_numpy_rgb_uint8 for its dimensions; the
        # per-frame image content is not stored in the converter itself (stitch_single_perspective
        # receives the target tensor directly).  We can therefore reuse the cached instance
        # whenever the geometry is unchanged, avoiding repeated kernel allocation.
        # NOTE: deliberately uses _vr_p2e_geometry (NOT _vr_geometry) for this check.
        # _vr_geometry is updated by the E2P branch above, so by the time we reach this
        # point it always equals geometry.  A separate tracking attribute ensures the
        # P2E converter is properly recreated when the geometry changes.
        if self._vr_p2e_converter is None or self._vr_p2e_geometry != geometry:
            self._vr_p2e_converter = PerspectiveConverter(
                img_numpy_rgb_uint8,
                device=self.models_processor.get_effective_torch_device(),
                geometry=geometry,
            )
            self._vr_p2e_geometry = geometry
        p2e_converter = self._vr_p2e_converter

        # VR-15: check stop_event in stitching loop so we can abort early
        # VR-07: iterate over list of (is_left_eye, tensor, theta, phi, fov) tuples
        for (
            _is_left_eye,
            _crop_tensor,
            _theta,
            _phi,
            _fov,
        ) in processed_perspective_crops_details:
            if stop_event is not None and stop_event.is_set():
                break
            p2e_converter.stitch_single_perspective(
                target_equirect_torch_cxhxw_rgb_uint8=final_equirect_torch_cxhxw_rgb_uint8,
                processed_crop_torch_cxhxw_rgb_uint8=_crop_tensor,
                theta=_theta,
                phi=_phi,
                fov=_fov,
                is_left_eye=_is_left_eye,
            )
            # FW-MEM-02: release the crop tensor immediately after stitching
            del _crop_tensor

        processed_tensor_rgb_uint8 = final_equirect_torch_cxhxw_rgb_uint8

        # --- Bounding box overlays on the stitched equirectangular image ---
        _det_faces_eq = [{"bbox": row[:4]} for row in bboxes_eq_np]
        if control.get("ShowAllDetectedFacesBBoxToggle", False) and _det_faces_eq:
            processed_tensor_rgb_uint8 = draw_bounding_boxes_on_detected_faces(
                processed_tensor_rgb_uint8, _det_faces_eq
            )
        if control.get("ShowByteTrackBBoxToggle", False) and _det_faces_eq:
            processed_tensor_rgb_uint8 = draw_bounding_boxes_on_detected_faces(
                processed_tensor_rgb_uint8, _det_faces_eq, color_rgb=[255, 165, 0]
            )

        # Cleanup
        # VR-08: equirect_converter is now self._vr_converter (cached); do not del it
        # Improvement K: p2e_converter is now self._vr_p2e_converter (cached); do not del it
        del processed_perspective_crops_details, analyzed_faces_for_vr
        # FW-MEM-1: removed torch.cuda.empty_cache() — calling it per-frame
        # defeats the CUDA caching allocator and causes unnecessary overhead.

        # VR-MEM-03: periodic CUDA allocator flush to prevent VRAM fragmentation
        # over long recording sessions. Per-worker counter
        # staggers flushes across 8 pool workers so they don't all flush simultaneously.
        # empty_cache() returns fragmented free blocks to CUDA; gc.collect() clears
        # Python cyclic garbage that may hold tensor references.
        self._vr_processed_count += 1
        if self._vr_processed_count % 300 == 0:
            import gc

            torch.cuda.empty_cache()
            gc.collect()

        # --- VR Compare/Mask view ---
        # Build side-by-side crop strips when Face Compare or Face Mask is active.
        if compare_mode_active_vr and vr_compare_crops:
            imgs_to_vstack = []
            for original_chw, processed_chw, mask_1chw_float in vr_compare_crops:
                imgs_to_cat: list[torch.Tensor] = []
                if self.is_view_face_compare:
                    imgs_to_cat.append(original_chw)
                    imgs_to_cat.append(processed_chw)
                elif not self.is_view_face_mask:
                    # Neither compare nor mask — shouldn't reach here, but show processed
                    imgs_to_cat.append(processed_chw)
                if self.is_view_face_mask and mask_1chw_float is not None:
                    mask_display = torch.sub(1, mask_1chw_float).repeat(3, 1, 1)
                    mask_display = torch.mul(mask_display, 255.0).type(torch.uint8)
                    imgs_to_cat.append(mask_display)
                if imgs_to_cat:
                    imgs_to_vstack.append(torch.cat(imgs_to_cat, dim=2))
            if imgs_to_vstack:
                max_width = max(t.size(2) for t in imgs_to_vstack)
                padded = [
                    torch.nn.functional.pad(t, (0, max_width - t.size(2), 0, 0))
                    for t in imgs_to_vstack
                ]
                return torch.cat(padded, dim=1)

        return processed_tensor_rgb_uint8

    def _face_makeup_sliders_on(self, parameters) -> bool:
        p = parameters.data if hasattr(parameters, "data") else parameters
        return any(
            p.get(f, False)
            for f in (
                "FaceMakeupEnableToggle",
                "HairMakeupEnableToggle",
                "EyeBrowsMakeupEnableToggle",
                "LipsMakeupEnableToggle",
            )
        )

    def _plane_multi_face_batch_key(
        self, parameters, control: dict, swap_on: bool, s_e: np.ndarray | None
    ) -> str | None:
        """Return ``SwapModelSelection`` when this face can join multi-face plane batch."""
        if not swap_on:
            return None
        if s_e is None or not isinstance(s_e, np.ndarray) or s_e.size == 0:
            return None
        if parameters.get("StrengthMode2EnableToggle", False):
            return None
        if self._secondary_swapper_requested(parameters):
            return None
        if parameters.get("StrengthEnableToggle", False):
            if ceil(float(parameters.get("StrengthAmountSlider", 100)) / 100.0) != 1:
                return None
        m = parameters.get("SwapModelSelection")
        if m == "Inswapper128":
            if self.models_processor.provider_name != "Custom":
                return None
            return m
        if m in self.GHOSTFACE_MODELS or m in self.HYPERSWAP_MODELS:
            return m
        return None

    def _primary_restorer_batch_param_tuple(
        self, parameters: dict, control: dict
    ) -> tuple:
        return (
            bool(parameters.get("FaceRestorerEnableToggle", False)),
            str(parameters.get("FaceRestorerDetTypeSelection", "")),
            str(parameters.get("FaceRestorerTypeSelection", "")),
            float(parameters.get("FaceFidelityWeightDecimalSlider", 0.9)),
            int(parameters.get("FaceRestorerBlendSlider", 100)),
            bool(parameters.get("FaceRestorerUltraLightOnnxToggle", False)),
            bool(parameters.get("FaceRestorerUltraLightOnLiveToggle", True)),
            bool(parameters.get("FaceRestorerUltraLightOnSmallFaceToggle", False)),
            float(parameters.get("FaceRestorerUltraLightScaleGeDecimalSlider", 2.0)),
            bool(parameters.get("FaceRestorerUltraLightPreferFp16Toggle", True)),
            float(control.get("DetectorScoreSlider", 0.5)),
            bool(parameters.get("FaceRestorerSubsampleEnableToggle", False)),
        )

    @staticmethod
    def _restorer_infer_cache_key(
        parameters: dict, control: dict, effective_restorer_type: str
    ) -> tuple:
        """Primary-restorer inputs that affect NN output — excludes blend / auto-blend UI.

        SwapModelSelection / SwapperResSelection are included because different
        swappers (and resolutions) use different alignment templates; reusing a
        restored crop from another swapper pastes it with the new tform and the
        face looks shifted in paused single-frame preview (play mode never hits
        this cache).
        """
        return (
            str(effective_restorer_type),
            str(parameters.get("FaceRestorerDetTypeSelection", "")),
            float(parameters.get("FaceFidelityWeightDecimalSlider", 0.9)),
            bool(parameters.get("FaceRestorerUltraLightOnnxToggle", False)),
            bool(parameters.get("FaceRestorerUltraLightOnLiveToggle", True)),
            bool(parameters.get("FaceRestorerUltraLightOnSmallFaceToggle", False)),
            float(parameters.get("FaceRestorerUltraLightScaleGeDecimalSlider", 2.0)),
            bool(parameters.get("FaceRestorerUltraLightPreferFp16Toggle", True)),
            float(control.get("DetectorScoreSlider", 0.5)),
            str(parameters.get("SwapModelSelection", "")),
            str(parameters.get("SwapperResSelection", "")),
            bool(parameters.get("SecondarySwapperEnableToggle", False)),
            str(parameters.get("SecondarySwapModelSelection", "")),
            str(parameters.get("SecondarySwapperResSelection", "")),
            int(parameters.get("SecondarySwapperBlendAmountSlider", 50)),
            int(parameters.get("SecondaryStrengthAmountSlider", 100)),
            str(parameters.get("SecondarySwapperBlendModeSelection", "Linear")),
            bool(parameters.get("SecondarySwapperHyperSwapMixEnableToggle", False)),
            int(parameters.get("OSDFaceTimestepSlider", 399)),
            float(parameters.get("OSDFaceLatentStrengthDecimalSlider", 1.0)),
            int(parameters.get("OSDFaceTimestep2Slider", 399)),
            float(parameters.get("OSDFaceLatentStrength2DecimalSlider", 1.0)),
        )

    @staticmethod
    def _restorer_infer_swap_fingerprint(swap: torch.Tensor) -> tuple:
        """Cheap content id for the pre-restorer swap crop (blend-slider fast path).

        Only blend / auto-blend UI should keep the cached NN output; any change to
        the swapped face (model, expression, masks feeding the crop, etc.) must miss.
        """
        t = swap.detach()
        if t.dim() != 3:
            return ("invalid", int(t.numel()))
        # Mean/std on GPU is fine; corner+center samples catch most geometry shifts.
        tf = t.float()
        c, h, w = int(tf.shape[0]), int(tf.shape[1]), int(tf.shape[2])
        cy, cx = h // 2, w // 2
        samples = (
            float(tf[0, 0, 0]),
            float(tf[0, 0, w - 1]),
            float(tf[0, h - 1, 0]),
            float(tf[0, h - 1, w - 1]),
            float(tf[0, cy, cx]),
            float(tf[min(1, c - 1), cy, cx]),
            float(tf[min(2, c - 1), cy, cx]),
        )
        return (
            c,
            h,
            w,
            float(tf.mean()),
            float(tf.std(unbiased=False)),
            samples,
        )

    def _try_reuse_cached_primary_restorer_output(
        self,
        *,
        infer_key: tuple,
        face_bucket_id: int | None,
        swap_fingerprint: tuple,
    ) -> torch.Tensor | None:
        if not self.is_single_frame:
            return None
        cache = getattr(self.video_processor, "_restorer_infer_cache", None)
        if not isinstance(cache, dict):
            return None
        bucket = int(face_bucket_id) if face_bucket_id is not None else 0
        if (
            cache.get("frame_number") != self.frame_number
            or cache.get("face_bucket_id") != bucket
            or cache.get("infer_key") != infer_key
            or cache.get("swap_fingerprint") != swap_fingerprint
        ):
            return None
        cached = cache.get("swap_restorecalc")
        if not isinstance(cached, torch.Tensor):
            return None
        dev = self.models_processor.get_effective_torch_device()
        return cached.to(device=dev, non_blocking=False)

    def _store_primary_restorer_infer_cache(
        self,
        swap_restorecalc: torch.Tensor,
        *,
        infer_key: tuple,
        face_bucket_id: int | None,
        swap_fingerprint: tuple,
    ) -> None:
        if not self.is_single_frame:
            return
        bucket = int(face_bucket_id) if face_bucket_id is not None else 0
        self.video_processor.clear_restorer_infer_cache()
        self.video_processor._restorer_infer_cache = {
            "frame_number": self.frame_number,
            "face_bucket_id": bucket,
            "infer_key": infer_key,
            "swap_fingerprint": swap_fingerprint,
            # CPU staging: blend-only reuse without pinning another 512² GPU tensor.
            "swap_restorecalc": swap_restorecalc.detach().cpu().contiguous().clone(),
        }

    def _plane_ordered_share_primary_restorer_batch_key(
        self, ordered: list[dict]
    ) -> bool:
        if len(ordered) < 2:
            return False
        if any(
            s["parameters"].get("FaceRestorerSubsampleEnableToggle", False)
            for s in ordered
        ):
            return False
        sm = ordered[0]["parameters"]["SwapModelSelection"]
        live = self._is_live_stream_face_input()
        key0 = self._primary_restorer_batch_param_tuple(
            ordered[0]["parameters"], ordered[0]["control"]
        )
        t0 = self.get_face_similarity_tform(sm, ordered[0]["kps_5"])
        if not ordered[0]["parameters"].get("FaceRestorerEnableToggle", False):
            return False
        if self._face_restorer_skip_for_small_face(
            ordered[0]["parameters"], float(t0.scale)
        ):
            return False
        rt0 = self._face_restorer_effective_type(
            ordered[0]["parameters"],
            ordered[0]["parameters"]["FaceRestorerTypeSelection"],
            float(t0.scale),
            is_live_stream=live,
        )
        for s in ordered[1:]:
            p = s["parameters"]
            c = s["control"]
            if p["SwapModelSelection"] != sm:
                return False
            if self._primary_restorer_batch_param_tuple(p, c) != key0:
                return False
            if not p.get("FaceRestorerEnableToggle", False):
                return False
            tf = self.get_face_similarity_tform(sm, s["kps_5"])
            if self._face_restorer_skip_for_small_face(p, float(tf.scale)):
                return False
            rt = self._face_restorer_effective_type(
                p,
                p["FaceRestorerTypeSelection"],
                float(tf.scale),
                is_live_stream=live,
            )
            if rt != rt0:
                return False
        return True

    def _gather_primary_restorer_batch_eligible(
        self,
        parameters: dict,
        restorer_effective_type: str,
        control: dict,
        tform_scale: float,
    ) -> bool:
        if parameters.get("FaceRestorerSubsampleEnableToggle", False):
            return False
        if not self.models_processor.face_restorers.restorer_ort_batched_attempt_enabled():
            return False
        if self._face_restorer_skip_for_small_face(parameters, tform_scale):
            return False
        if not parameters.get("FaceRestorerEnableToggle", False):
            return False
        if parameters.get("FaceRestorerDetTypeSelection") != "Original":
            return False
        if restorer_effective_type not in ("GFPGAN-v1.4", "CodeFormer"):
            return False
        return True

    @staticmethod
    def _perf009_interval_run_neural(tick_1based: int, interval: int) -> bool:
        """True on frames where the heavy restorer should run (first frame always)."""
        iv = max(2, min(8, int(interval)))
        t = max(1, int(tick_1based))
        return ((t - 1) % iv) == 0

    @staticmethod
    def _perf009_motion_exceeds(
        swap: torch.Tensor, anchor: torch.Tensor | None, thr: float
    ) -> bool:
        if thr <= 0.0 or anchor is None or swap.shape != anchor.shape:
            return False
        diff = (swap.float() - anchor.float()).abs().mean().item() / 255.0
        return diff > float(thr)

    def _face_restorer_param_bucket_id(
        self,
        *,
        face_id_str: str | None = None,
        target_face: Any = None,
        stable_object: Any = None,
    ) -> int:
        """Stable hash slot for PERF-009 (must not use id(ParametersDict) — rebuilt each frame)."""
        bucket = self._param_bucket_id_of(face_id_str, target_face, stable_object)
        # The bucket changes when the parameters are copied (markers, paused frame);
        # what is kept for the whole video goes by the face itself.
        if face_id_str is None:
            card = target_face if target_face is not None else stable_object
            face_id_str = str(getattr(card, "face_id", "") or "")
        if len(self._face_id_by_bucket) >= 256:
            self._face_id_by_bucket.clear()
        self._face_id_by_bucket[bucket] = face_id_str
        return bucket

    def _param_bucket_id_of(
        self, face_id_str: str | None, target_face: Any, stable_object: Any
    ) -> int:
        if face_id_str is not None:
            b = self.parameters.get(face_id_str)
            if isinstance(b, dict):
                return id(b)
            return hash(face_id_str) & 0x7FFFFFFF
        if target_face is not None:
            fid = str(getattr(target_face, "face_id", "") or "")
            if fid:
                b = self.parameters.get(fid)
                if isinstance(b, dict):
                    return id(b)
                return hash(fid) & 0x7FFFFFFF
        if stable_object is not None:
            return id(stable_object)
        return 0

    @staticmethod
    def _osdface_restorer_kwargs(parameters: dict, slot_id: int = 1) -> dict:
        if int(slot_id) == 2:
            ts_key = "OSDFaceTimestep2Slider"
            ls_key = "OSDFaceLatentStrength2DecimalSlider"
        else:
            ts_key = "OSDFaceTimestepSlider"
            ls_key = "OSDFaceLatentStrengthDecimalSlider"
        try:
            ts = int(parameters.get(ts_key, 399) or 399)
        except (TypeError, ValueError):
            ts = 399
        try:
            ls = float(parameters.get(ls_key, 1.0) or 1.0)
        except (TypeError, ValueError):
            ls = 1.0
        return {
            "osdface_timestep": ts,
            "osdface_latent_strength": ls,
        }

    def _apply_facerestorer_maybe_offloaded(
        self,
        swap: torch.Tensor,
        control: dict,
        parameters: dict,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        mp = self.models_processor

        def _run(t: torch.Tensor) -> torch.Tensor:
            kwargs.update(
                self._osdface_restorer_kwargs(
                    parameters, kwargs.get("slot_id", 1)
                )
            )
            return mp.apply_facerestorer(t, *args, **kwargs)

        return _run(swap)

    def _try_apply_facerestorer_batched_maybe_offloaded(
        self,
        stacked: torch.Tensor,
        restorer_type: str,
        fidelity_weight: float,
        control: dict,
        parameters: dict,
    ) -> torch.Tensor | None:
        mp = self.models_processor
        return mp.try_apply_facerestorer_batched_original_stack(
            stacked, restorer_type, fidelity_weight
        )

    def _enhance_frame_maybe_offloaded(
        self, tensor: torch.Tensor, control: dict
    ) -> torch.Tensor:
        mp = self.models_processor
        return self.frame_enhancers.enhance_core(tensor, control=control)

    def _apply_primary_facerestorer_maybe_subsampled(
        self,
        swap: torch.Tensor,
        parameters: dict,
        control: dict,
        kps_ref,
        dmd_lm68_crop,
        _rt1: str,
        swapper_autores_track_id: int,
        param_bucket_id: int | None,
        blend_dst: np.ndarray | None = None,
    ) -> torch.Tensor:
        """PERF-009: run primary Face Restorer every N frames; reuse improvement delta in between."""
        det_type = parameters["FaceRestorerDetTypeSelection"]

        def _run_nn() -> torch.Tensor:
            return self._apply_facerestorer_maybe_offloaded(
                swap,
                control,
                parameters,
                det_type,
                _rt1,
                parameters["FaceRestorerBlendSlider"],
                parameters["FaceFidelityWeightDecimalSlider"],
                control["DetectorScoreSlider"],
                kps_ref,
                slot_id=1,
                dmd_landmarks_68_crop=dmd_lm68_crop,
                blend_dst=blend_dst,
            )

        if not parameters.get("FaceRestorerSubsampleEnableToggle", False):
            return _run_nn()
        if str(_rt1) == "OSDFace":
            return _run_nn()
        if self.is_single_frame:
            return _run_nn()
        if os.environ.get(
            "VISIOMASTER_DISABLE_RESTORER_SUBSAMPLE", ""
        ).strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            return _run_nn()

        try:
            interval = int(parameters.get("FaceRestorerSubsampleIntervalSlider", 3))
        except (TypeError, ValueError):
            interval = 3
        try:
            motion_thr = float(
                parameters.get("FaceRestorerSubsampleMotionDecimalSlider", "0.08")
            )
        except (TypeError, ValueError):
            motion_thr = 0.08

        wid = int(self.worker_id)
        tid = int(swapper_autores_track_id)
        h, w = int(swap.shape[-2]), int(swap.shape[-1])
        bucket = int(param_bucket_id) if param_bucket_id is not None else 0
        if bucket == 0:
            # Last resort: callers should pass worker face-bucket id or stable QObject id.
            bucket = hash(id(parameters)) & 0x7FFFFFFF
        cache_key = (wid, tid, bucket, str(_rt1), h, w)

        od = self._face_restorer_subsample_cache
        if cache_key not in od:
            if len(od) >= self._FACE_RESTORER_SUBSAMPLE_CACHE_MAX:
                od.popitem(last=False)
            od[cache_key] = {"tick": 0, "delta": None, "anchor": None}
        else:
            od.move_to_end(cache_key)
        st = od[cache_key]
        st["tick"] = int(st["tick"]) + 1
        tick = int(st["tick"])

        delta = st.get("delta")
        anchor = st.get("anchor")
        run_nn = delta is None or self._perf009_interval_run_neural(tick, interval)
        if not run_nn and self._perf009_motion_exceeds(swap, anchor, motion_thr):
            run_nn = True

        if not run_nn and isinstance(delta, torch.Tensor) and delta.shape == swap.shape:
            approx = (swap.float() + delta).clamp_(0.0, 255.0)
            return approx

        out = _run_nn()
        st["anchor"] = swap.detach().clone()
        st["delta"] = (out.float() - swap.float()).detach()
        return out

    def _plane_swap_prefetched_apply_swap_core_sequence(
        self,
        img: torch.Tensor,
        ordered: list[dict],
        prefetched_list: list[torch.Tensor],
        batch_snap: torch.Tensor,
        source_latent_cache: dict | None,
        edit_button_is_checked_global: bool,
        native_mask_list: list[torch.Tensor] | None = None,
        prefetched_prev_list: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """PERF-008: optional batched primary restorer before paste (plane multi-face prefetch)."""

        def _native_mask_for(index: int) -> torch.Tensor | None:
            if native_mask_list is None or index >= len(native_mask_list):
                return None
            return native_mask_list[index]

        def _prev_face_for(index: int) -> torch.Tensor | None:
            """HWC float [0,1] original crop for fractional Strength lerp (matches sequential)."""
            if prefetched_prev_list is None or index >= len(prefetched_prev_list):
                return None
            return prefetched_prev_list[index]

        use_gather = (
            len(ordered) >= 2
            and len(prefetched_list) == len(ordered)
            and self._plane_ordered_share_primary_restorer_batch_key(ordered)
            and self.models_processor.face_restorers.restorer_ort_batched_attempt_enabled()
        )
        gather_tails: list | None = [] if use_gather else None
        out_img = img
        if gather_tails is not None:
            for _idx, (s, pre) in enumerate(zip(ordered, prefetched_list)):
                try:
                    self.swap_core(
                        out_img,
                        s["kps_5"],
                        s["kps_all"],
                        s_e=s["s_e"],
                        t_e=s["t_e"],
                        parameters=s["parameters"],
                        control=s["control"],
                        dfm_model_name=s["parameters"]["DFMModelSelection"],
                        kv_map=s["kv_map"],
                        source_latent_cache=source_latent_cache,
                        prefetched_swap_chw_uint8=pre,
                        prefetched_prev_face_hwc=_prev_face_for(_idx),
                        prefetched_native_mask=_native_mask_for(_idx),
                        alignment_img=batch_snap,
                        blendswap_source_rgb112=s.get("blendswap_src112"),
                        uniface_source_rgb256=s.get("uniface_src256"),
                        gather_pre_primary_restorer_tails=gather_tails,
                        face_restorer_param_bucket_id=s.get("face_restorer_bucket_id"),
                        yawnet_deg=s.get("yawnet_deg"),
                    )
                except _GatherPrePrimaryRestorer:
                    continue
            bo: torch.Tensor | None = None
            if len(gather_tails) == len(ordered):
                p0 = ordered[0]["parameters"]
                sm0 = p0["SwapModelSelection"]
                fdw = float(p0["FaceFidelityWeightDecimalSlider"])
                tf0 = self.get_face_similarity_tform(sm0, ordered[0]["kps_5"])
                rt0 = self._face_restorer_effective_type(
                    p0,
                    p0["FaceRestorerTypeSelection"],
                    float(tf0.scale),
                    is_live_stream=self._is_live_stream_face_input(),
                )
                stacked = torch.stack([t[0] for t in gather_tails], dim=0).float()
                bo = self._try_apply_facerestorer_batched_maybe_offloaded(
                    stacked,
                    rt0,
                    fdw,
                    ordered[0]["control"],
                    p0,
                )
            if bo is not None and bo.shape[0] == len(ordered):
                out_img = img
                for s, pre, entry, row in zip(
                    ordered, prefetched_list, gather_tails, bo.unbind(0)
                ):
                    _pre_swap, _swap_orig, fn = entry
                    out_img, s["fface"]["original_face"], s["fface"]["swap_mask"] = fn(
                        row.contiguous()
                    )
                    if edit_button_is_checked_global and self._face_makeup_sliders_on(
                        s["parameters"]
                    ):
                        _pd = (
                            s["parameters"].data
                            if hasattr(s["parameters"], "data")
                            else s["parameters"]
                        )
                        out_img = self.frame_edits.swap_edit_face_core_makeup(
                            out_img, s["fface"]["kps_all"], _pd, s["control"]
                        )
                return out_img

        for _idx, (s, pre) in enumerate(zip(ordered, prefetched_list)):
            out_img, s["fface"]["original_face"], s["fface"]["swap_mask"] = (
                self.swap_core(
                    out_img,
                    s["kps_5"],
                    s["kps_all"],
                    s_e=s["s_e"],
                    t_e=s["t_e"],
                    parameters=s["parameters"],
                    control=s["control"],
                    dfm_model_name=s["parameters"]["DFMModelSelection"],
                    kv_map=s["kv_map"],
                    source_latent_cache=source_latent_cache,
                    prefetched_swap_chw_uint8=pre,
                    prefetched_prev_face_hwc=_prev_face_for(_idx),
                    prefetched_native_mask=_native_mask_for(_idx),
                    alignment_img=batch_snap,
                    blendswap_source_rgb112=s.get("blendswap_src112"),
                    uniface_source_rgb256=s.get("uniface_src256"),
                    face_restorer_param_bucket_id=s.get("face_restorer_bucket_id"),
                    yawnet_deg=s.get("yawnet_deg"),
                )
            )
            if edit_button_is_checked_global and self._face_makeup_sliders_on(
                s["parameters"]
            ):
                _pd = (
                    s["parameters"].data
                    if hasattr(s["parameters"], "data")
                    else s["parameters"]
                )
                out_img = self.frame_edits.swap_edit_face_core_makeup(
                    out_img, s["fface"]["kps_all"], _pd, s["control"]
                )
        return out_img

    def _flush_plane_swap_all_batch(
        self,
        img: torch.Tensor,
        specs: list[dict],
        snap: torch.Tensor | None,
        source_latent_cache: dict | None,
        edit_button_is_checked_global: bool,
    ) -> torch.Tensor:
        if not specs:
            return img
        try:
            if len(specs) == 1:
                s0 = specs[0]
                img, s0["fface"]["original_face"], s0["fface"]["swap_mask"] = (
                    self.swap_core(
                        img,
                        s0["kps_5"],
                        s0["kps_all"],
                        s_e=s0["s_e"],
                        t_e=s0["t_e"],
                        parameters=s0["parameters"],
                        control=s0["control"],
                        dfm_model_name=s0["parameters"]["DFMModelSelection"],
                        kv_map=s0["kv_map"],
                        source_latent_cache=source_latent_cache,
                        blendswap_source_rgb112=s0.get("blendswap_src112"),
                        uniface_source_rgb256=s0.get("uniface_src256"),
                        swapper_autores_track_id=int(s0.get("swap_tid", -1)),
                        face_restorer_param_bucket_id=s0.get("face_restorer_bucket_id"),
                        yawnet_deg=s0.get("yawnet_deg"),
                    )
                )
                if edit_button_is_checked_global and self._face_makeup_sliders_on(
                    s0["parameters"]
                ):
                    _pd = (
                        s0["parameters"].data
                        if hasattr(s0["parameters"], "data")
                        else s0["parameters"]
                    )
                    img = self.frame_edits.swap_edit_face_core_makeup(
                        img, s0["fface"]["kps_all"], _pd, s0["control"]
                    )
                return img
            assert snap is not None
            sel = specs[0]["parameters"]["SwapModelSelection"]
            if sel == "Inswapper128":
                return self._run_inswapper128_batched_plane_swap_all(
                    img,
                    snap,
                    specs,
                    source_latent_cache,
                    edit_button_is_checked_global,
                )
            if sel in self.GHOSTFACE_MODELS or sel in self.HYPERSWAP_MODELS:
                return self._run_ort_256_swapper_batched_plane_swap_all(
                    img,
                    snap,
                    specs,
                    source_latent_cache,
                    edit_button_is_checked_global,
                    sel,
                )
            out = img
            for sp in specs:
                out, sp["fface"]["original_face"], sp["fface"]["swap_mask"] = (
                    self.swap_core(
                        out,
                        sp["kps_5"],
                        sp["kps_all"],
                        s_e=sp["s_e"],
                        t_e=sp["t_e"],
                        parameters=sp["parameters"],
                        control=sp["control"],
                        dfm_model_name=sp["parameters"]["DFMModelSelection"],
                        kv_map=sp["kv_map"],
                        source_latent_cache=source_latent_cache,
                        blendswap_source_rgb112=sp.get("blendswap_src112"),
                        uniface_source_rgb256=sp.get("uniface_src256"),
                        swapper_autores_track_id=int(sp.get("swap_tid", -1)),
                        face_restorer_param_bucket_id=sp.get("face_restorer_bucket_id"),
                        yawnet_deg=sp.get("yawnet_deg"),
                    )
                )
                if edit_button_is_checked_global and self._face_makeup_sliders_on(
                    sp["parameters"]
                ):
                    _pd = (
                        sp["parameters"].data
                        if hasattr(sp["parameters"], "data")
                        else sp["parameters"]
                    )
                    out = self.frame_edits.swap_edit_face_core_makeup(
                        out, sp["fface"]["kps_all"], _pd, sp["control"]
                    )
            return out
        except Exception as e:
            print(
                f"[ERROR] Plane swap batch flush failed ({e}); falling back sequential."
            )
            out = img
            for sp in specs:
                try:
                    out, sp["fface"]["original_face"], sp["fface"]["swap_mask"] = (
                        self.swap_core(
                            out,
                            sp["kps_5"],
                            sp["kps_all"],
                            s_e=sp["s_e"],
                            t_e=sp["t_e"],
                            parameters=sp["parameters"],
                            control=sp["control"],
                            dfm_model_name=sp["parameters"]["DFMModelSelection"],
                            kv_map=sp["kv_map"],
                            source_latent_cache=source_latent_cache,
                            blendswap_source_rgb112=sp.get("blendswap_src112"),
                            uniface_source_rgb256=sp.get("uniface_src256"),
                            swapper_autores_track_id=int(sp.get("swap_tid", -1)),
                            face_restorer_param_bucket_id=sp.get(
                                "face_restorer_bucket_id"
                            ),
                            yawnet_deg=sp.get("yawnet_deg"),
                        )
                    )
                    if edit_button_is_checked_global and self._face_makeup_sliders_on(
                        sp["parameters"]
                    ):
                        _pd = (
                            sp["parameters"].data
                            if hasattr(sp["parameters"], "data")
                            else sp["parameters"]
                        )
                        out = self.frame_edits.swap_edit_face_core_makeup(
                            out, sp["fface"]["kps_all"], _pd, sp["control"]
                        )
                except Exception as e2:
                    print(f"[ERROR] Sequential swap fallback failed: {e2}")
                    self._recover_from_swap_oom(e2)
            return out
        finally:
            specs.clear()

    @timed("Swap (Inswapper128)")
    def _run_inswapper128_batched_plane_swap_all(
        self,
        img: torch.Tensor,
        batch_snap: torch.Tensor,
        specs: list[dict],
        source_latent_cache: dict | None,
        edit_button_is_checked_global: bool,
    ) -> torch.Tensor:
        ordered = sorted(specs, key=lambda x: x["det_index"])
        device = self.models_processor.get_effective_torch_device()
        chw_tiles: list[torch.Tensor] = []
        lat_rows: list[torch.Tensor] = []
        prev_hwc_list: list[torch.Tensor] = []

        def _sequential_from_ordered() -> torch.Tensor:
            out_img = img
            for sp in ordered:
                out_img, sp["fface"]["original_face"], sp["fface"]["swap_mask"] = (
                    self.swap_core(
                        out_img,
                        sp["kps_5"],
                        sp["kps_all"],
                        s_e=sp["s_e"],
                        t_e=sp["t_e"],
                        parameters=sp["parameters"],
                        control=sp["control"],
                        dfm_model_name=sp["parameters"]["DFMModelSelection"],
                        kv_map=sp["kv_map"],
                        source_latent_cache=source_latent_cache,
                        blendswap_source_rgb112=sp.get("blendswap_src112"),
                        uniface_source_rgb256=sp.get("uniface_src256"),
                        face_restorer_param_bucket_id=sp.get("face_restorer_bucket_id"),
                        yawnet_deg=sp.get("yawnet_deg"),
                    )
                )
                if edit_button_is_checked_global and self._face_makeup_sliders_on(
                    sp["parameters"]
                ):
                    _pd = (
                        sp["parameters"].data
                        if hasattr(sp["parameters"], "data")
                        else sp["parameters"]
                    )
                    out_img = self.frame_edits.swap_edit_face_core_makeup(
                        out_img, sp["fface"]["kps_all"], _pd, sp["control"]
                    )
            return out_img

        for s in ordered:
            params = s["parameters"]
            swap_model = params["SwapModelSelection"]
            tform = self.get_face_similarity_tform(swap_model, s["kps_5"])
            _interp = (
                "bicubic"
                if params.get("FaceAlignmentInterpolation", "Bilinear") == "Bicubic"
                else "bilinear"
            )
            _only_256 = self._alignment_only_256(swap_model, params)
            original_faces = self.get_transformed_and_scaled_faces(
                tform,
                batch_snap,
                interp_mode=_interp,
                only_256=_only_256,
            )
            original_faces, _ = self._shape_original_faces_before_swap(
                original_faces, tform, s["kps_5"], params, _only_256
            )
            _sl = None
            if source_latent_cache is not None and s["s_e"] is not None:
                _m = str(swap_model)
                _sl = source_latent_cache.get((id(s["s_e"]), _m))
                if _sl is None:
                    try:
                        _sl = source_latent_cache.get(
                            ("h", hash(s["s_e"].tobytes()), _m)
                        )
                    except Exception:
                        pass
            dbg = s["control"].get("CommandLineDebugEnableToggle", False)
            inp_f, _dfm, dim, latent = self.get_affined_face_dim_and_swapping_latents(
                original_faces,
                swap_model,
                params["DFMModelSelection"],
                s["s_e"],
                s["t_e"],
                params,
                dbg,
                tform,
                cached_source_latent_torch=_sl,
                source_latent_out_cache=source_latent_cache,
                blendswap_source_rgb112=s.get("blendswap_src112"),
                uniface_source_rgb256=s.get("uniface_src256"),
                swapper_autores_track_id=int(s.get("fface", {}).get("track_id", -1)),
            )
            if inp_f is None or dim != 1 or latent is None:
                return _sequential_from_ordered()
            # Match swap_core → get_swapped preprocessing (FaceAdj, /255, pre-swap sharpness).
            w_chw = inp_f
            if params.get("FaceAdjEnableToggle", False):
                w_chw = v2.functional.affine(
                    w_chw,
                    0,
                    (0, 0),
                    1 + float(params["FaceScaleAmountSlider"]) / 100.0,
                    0,
                    center=(float(dim * 128 / 2), float(dim * 128 / 2)),
                    interpolation=v2.InterpolationMode.BILINEAR,
                )
            hwc = w_chw.permute(1, 2, 0).contiguous().float() / 255.0
            if float(params.get("PreSwapSharpnessDecimalSlider", 1.0)) != 1.0:
                _sh = hwc.permute(2, 0, 1)
                _sh = v2.functional.adjust_sharpness(
                    _sh, float(params["PreSwapSharpnessDecimalSlider"])
                )
                hwc = _sh.permute(1, 2, 0)
            tchw = hwc.permute(2, 0, 1).unsqueeze(0).contiguous()
            chw_tiles.append(tchw)
            prev_hwc_list.append(hwc.detach())
            lt = latent
            if lt.dim() == 1:
                lr = lt.unsqueeze(0)
            else:
                lr = lt
            lat_rows.append(lr)

        batch_in = torch.cat(chw_tiles, dim=0).to(device=device, dtype=torch.float32)
        lat_mat = torch.cat(lat_rows, dim=0).to(device=device, dtype=torch.float32)
        if lat_mat.dim() != 2 or lat_mat.shape[1] != 512:
            return _sequential_from_ordered()
        batch_out = torch.empty_like(batch_in)
        self.models_processor.run_inswapper_batched(batch_in, lat_mat, batch_out)
        prefetched_list: list[torch.Tensor] = []
        for bi in range(batch_out.shape[0]):
            prefetched_list.append(
                (batch_out[bi] * 255.0).clamp(0, 255).to(torch.uint8)
            )

        return self._plane_swap_prefetched_apply_swap_core_sequence(
            img,
            ordered,
            prefetched_list,
            batch_snap,
            source_latent_cache,
            edit_button_is_checked_global,
            prefetched_prev_list=prev_hwc_list,
        )

    @timed(_batched_swap_name)
    def _run_ort_256_swapper_batched_plane_swap_all(
        self,
        img: torch.Tensor,
        batch_snap: torch.Tensor,
        specs: list[dict],
        source_latent_cache: dict | None,
        edit_button_is_checked_global: bool,
        swapper_model: str,
    ) -> torch.Tensor:
        """GhostFace / HyperSwap: one ORT batch B×256² when the engine accepts dynamic N.

        I/O contract matches ``swap_core`` / ``get_swapped_and_prev_face``: target and
        output are CHW float in ``[-1, 1]`` (not ``[0, 1]`` like Inswapper128 batch).
        """
        ordered = sorted(specs, key=lambda x: x["det_index"])
        device = self.models_processor.get_effective_torch_device()
        chw_tiles: list[torch.Tensor] = []
        lat_rows: list[torch.Tensor] = []
        prev_hwc_list: list[torch.Tensor] = []

        def _sequential_from_ordered() -> torch.Tensor:
            out_img = img
            for sp in ordered:
                out_img, sp["fface"]["original_face"], sp["fface"]["swap_mask"] = (
                    self.swap_core(
                        out_img,
                        sp["kps_5"],
                        sp["kps_all"],
                        s_e=sp["s_e"],
                        t_e=sp["t_e"],
                        parameters=sp["parameters"],
                        control=sp["control"],
                        dfm_model_name=sp["parameters"]["DFMModelSelection"],
                        kv_map=sp["kv_map"],
                        source_latent_cache=source_latent_cache,
                        blendswap_source_rgb112=sp.get("blendswap_src112"),
                        uniface_source_rgb256=sp.get("uniface_src256"),
                        face_restorer_param_bucket_id=sp.get("face_restorer_bucket_id"),
                        yawnet_deg=sp.get("yawnet_deg"),
                    )
                )
                if edit_button_is_checked_global and self._face_makeup_sliders_on(
                    sp["parameters"]
                ):
                    _pd = (
                        sp["parameters"].data
                        if hasattr(sp["parameters"], "data")
                        else sp["parameters"]
                    )
                    out_img = self.frame_edits.swap_edit_face_core_makeup(
                        out_img, sp["fface"]["kps_all"], _pd, sp["control"]
                    )
            return out_img

        for s in ordered:
            params = s["parameters"]
            if params["SwapModelSelection"] != swapper_model:
                return _sequential_from_ordered()
            tform = self.get_face_similarity_tform(swapper_model, s["kps_5"])
            _interp = (
                "bicubic"
                if params.get("FaceAlignmentInterpolation", "Bilinear") == "Bicubic"
                else "bilinear"
            )
            _only_256 = self._alignment_only_256(swapper_model, params)
            original_faces = self.get_transformed_and_scaled_faces(
                tform,
                batch_snap,
                interp_mode=_interp,
                only_256=_only_256,
            )
            original_faces, _ = self._shape_original_faces_before_swap(
                original_faces, tform, s["kps_5"], params, _only_256
            )
            _sl = None
            if source_latent_cache is not None and s["s_e"] is not None:
                _m = str(swapper_model)
                _sl = source_latent_cache.get((id(s["s_e"]), _m))
                if _sl is None:
                    try:
                        _sl = source_latent_cache.get(
                            ("h", hash(s["s_e"].tobytes()), _m)
                        )
                    except Exception:
                        pass
            dbg = s["control"].get("CommandLineDebugEnableToggle", False)
            inp_f, _dfm, dim, latent = self.get_affined_face_dim_and_swapping_latents(
                original_faces,
                swapper_model,
                params["DFMModelSelection"],
                s["s_e"],
                s["t_e"],
                params,
                dbg,
                tform,
                cached_source_latent_torch=_sl,
                source_latent_out_cache=source_latent_cache,
                blendswap_source_rgb112=s.get("blendswap_src112"),
                uniface_source_rgb256=s.get("uniface_src256"),
                swapper_autores_track_id=int(s.get("fface", {}).get("track_id", -1)),
            )
            if inp_f is None or dim != 2 or latent is None:
                return _sequential_from_ordered()
            w_chw = inp_f
            if params.get("FaceAdjEnableToggle", False):
                w_chw = v2.functional.affine(
                    w_chw,
                    0,
                    (0, 0),
                    1 + float(params["FaceScaleAmountSlider"]) / 100.0,
                    0,
                    center=(float(dim * 128 / 2), float(dim * 128 / 2)),
                    interpolation=v2.InterpolationMode.BILINEAR,
                )
            # Match swap_core: CHW uint8 → HWC [0,1] (sharpness) → CHW [-1,1].
            hwc = w_chw.permute(1, 2, 0).contiguous().float() / 255.0
            if float(params.get("PreSwapSharpnessDecimalSlider", 1.0)) != 1.0:
                _sh = hwc.permute(2, 0, 1)
                _sh = v2.functional.adjust_sharpness(
                    _sh, float(params["PreSwapSharpnessDecimalSlider"])
                )
                hwc = _sh.permute(1, 2, 0)
            tchw = (hwc.permute(2, 0, 1) * 2.0 - 1.0).unsqueeze(0).contiguous()
            chw_tiles.append(tchw)
            prev_hwc_list.append(hwc.detach())
            lt = latent
            lr = lt.unsqueeze(0) if lt.dim() == 1 else lt
            lat_rows.append(lr)

        batch_in = torch.cat(chw_tiles, dim=0).to(device=device, dtype=torch.float32)
        lat_mat = torch.cat(lat_rows, dim=0).to(device=device, dtype=torch.float32)
        if lat_mat.dim() != 2 or lat_mat.shape[1] != 512:
            return _sequential_from_ordered()
        batch_out = torch.empty_like(batch_in)
        batch_mask: torch.Tensor | None = None
        ok = False
        if swapper_model in self.GHOSTFACE_MODELS:
            ok = self.models_processor.run_swapper_ghostface_batched(
                batch_in, lat_mat, batch_out, swapper_model
            )
        elif swapper_model in self.HYPERSWAP_MODELS:
            if any(
                self._hyperswap_native_mask_strength(swapper_model, s["parameters"])
                > 0.0
                for s in ordered
            ):
                batch_mask = torch.empty(
                    (batch_in.shape[0], 1, batch_in.shape[-2], batch_in.shape[-1]),
                    dtype=torch.float32,
                    device=device,
                ).contiguous()
            ok = self.models_processor.run_hyperswap_batched(
                batch_in, lat_mat, batch_out, swapper_model, mask_output=batch_mask
            )
            if batch_mask is not None and not (
                ok and self.models_processor.hyperswap_native_mask_ready()
            ):
                batch_mask = None
        if not ok:
            return _sequential_from_ordered()

        prefetched_list: list[torch.Tensor] = []
        for bi in range(batch_out.shape[0]):
            prefetched_list.append(
                (batch_out[bi] * 127.5 + 127.5).clamp(0, 255).to(torch.uint8)
            )
        native_mask_list: list[torch.Tensor] | None = None
        if batch_mask is not None:
            native_mask_list = [batch_mask[bi] for bi in range(batch_mask.shape[0])]

        return self._plane_swap_prefetched_apply_swap_core_sequence(
            img,
            ordered,
            prefetched_list,
            batch_snap,
            source_latent_cache,
            edit_button_is_checked_global,
            native_mask_list=native_mask_list,
            prefetched_prev_list=prev_hwc_list,
        )

    def _process_frame_standard(
        self,
        processed_tensor_rgb_uint8: torch.Tensor,
        control: dict,
        stop_event: threading.Event,
        perf_stages: Optional[_PerfStageCollector] = None,
    ) -> torch.Tensor:
        """
        Handles the standard (flat) processing logic:
        - Rotation
        - Detection
        - Swapping/Editing
        - Overlays (BBox, Landmarks, Comparison)
        """
        # FW-RACE-02: read button state from snapshotted feeder dict, not live Qt buttons
        swap_button_is_checked_global = self.main_window.swapfacesButton.isChecked()
        edit_button_is_checked_global = self.main_window.editFacesButton.isChecked()

        # FW-RACE-01: snapshot target_faces under lock so the worker thread never
        # iterates the live dict while the UI thread may be modifying it.
        with self.lock:
            target_faces_snapshot = dict(self.main_window.target_faces)
            _checked_inputs_ordered = checked_input_face_buttons(self.main_window)

        _sequential_match_active = swap_all_match_active(control)
        _rr_assignment_mode = (
            swap_all_assignment_mode(control) if _sequential_match_active else "index"
        )
        _rr_input_rotate_offset = (
            int(control.get("SequentialInputRotateOffsetSlider", 0))
            if _sequential_match_active and _rr_assignment_mode == "index"
            else 0
        )
        if not _sequential_match_active:
            self._reset_sequential_rotate_stabilizer()

        det_faces_data_for_display = []

        img = processed_tensor_rgb_uint8
        # FW-QUAL-11: rename img_x/img_y to img_w/img_h for clarity
        img_w, img_h = img.size(2), img.size(1)
        scale_applied = False

        # FW-BUG-06: Upscale small frames so the shorter side is at least 512px before detection
        if img_w < 512 or img_h < 512:
            if img_w <= img_h:
                new_h, new_w = int(512 * img_h / img_w), 512
            else:
                new_h, new_w = 512, int(512 * img_w / img_h)
            # FW-ROBUST-2: respect the user's interpolation setting rather than
            # always using the default (NEAREST / BILINEAR depending on build)
            # FW-PERF-08 / FW-MEM-02: LRU-bounded cache of v2.Resize objects to avoid
            # re-constructing the same transform on every frame (max 16 entries).
            _up_key = (new_h, new_w, self.interpolation_scaleback, False)
            if _up_key in self._resize_cache:
                self._resize_cache.move_to_end(_up_key)
            else:
                if len(self._resize_cache) >= self._RESIZE_CACHE_MAX:
                    self._resize_cache.popitem(last=False)
                self._resize_cache[_up_key] = v2.Resize(
                    (new_h, new_w),
                    interpolation=self.interpolation_scaleback,
                    antialias=False,
                )
            img = self._resize_cache[_up_key](img)
            scale_applied = True
            if self.precomputed_bboxes is not None:
                ratio_w = new_w / img_w
                ratio_h = new_h / img_h
                self.precomputed_bboxes = [b.copy() for b in self.precomputed_bboxes]
                for b in self.precomputed_bboxes:
                    b[0] *= ratio_w
                    b[2] *= ratio_w
                    b[1] *= ratio_h
                    b[3] *= ratio_h
                if self.precomputed_kpss_5 is not None:
                    self.precomputed_kpss_5 = [
                        k.copy() for k in self.precomputed_kpss_5
                    ]
                    for k in self.precomputed_kpss_5:
                        k[:, 0] *= ratio_w
                        k[:, 1] *= ratio_h
                if self.precomputed_kpss is not None:
                    self.precomputed_kpss = [
                        k.copy() if k is not None else None
                        for k in self.precomputed_kpss
                    ]
                    for k in self.precomputed_kpss:
                        if k is not None:
                            k[:, 0] *= ratio_w
                            k[:, 1] *= ratio_h
                if self.precomputed_kpss_203 is not None:
                    _pk = np.asarray(self.precomputed_kpss_203, dtype=np.float32).copy()
                    if _pk.ndim == 3 and _pk.shape[1:] == (203, 2):
                        _pk[:, :, 0] *= ratio_w
                        _pk[:, :, 1] *= ratio_h
                        self.precomputed_kpss_203 = _pk

        # Manual Rotation
        if control["ManualRotationEnableToggle"]:
            img = v2.functional.rotate(
                img,
                angle=control["ManualRotationAngleSlider"],
                interpolation=v2.InterpolationMode.BILINEAR,
                expand=True,
            )

        if perf_stages is not None:
            perf_stages.mark("std_upscale_rotate")

        # --- DETECTION PHASE ---
        # Video/webcam: feeder runs detection in frame order so FaceDetectionInterval +
        # ByteTrack skip paths work. VR180 / single-frame preview: run here (fallback).

        std_detect_track_ids: list[int] | None = None
        if (
            getattr(self, "precomputed_bboxes", None) is not None
            and getattr(self, "precomputed_kpss_5", None) is not None
        ):
            bboxes = self.precomputed_bboxes
            kpss_5 = self.precomputed_kpss_5
            kpss = self.precomputed_kpss
            std_detect_track_ids = getattr(self, "precomputed_track_ids", None)
            kpss_203 = getattr(self, "precomputed_kpss_203", None)
        else:
            use_landmark, landmark_mode, from_points = (
                control.get("LandmarkDetectToggle", True),
                control.get("LandmarkDetectModelSelection", "203"),
                control.get("DetectFromPointsToggle", False),
            )

            _local_out_track: list[int] | None = (
                [] if _sequential_match_active else None
            )
            _bypass_bt_std = not (
                _sequential_match_active
                and control.get("FaceTrackingEnableToggle", False)
            )
            requires_203 = _requires_203_landmarks(
                self.parameters, edit_button_is_checked_global
            )

            # --- Strict Early Exit (No Targets in Single-Frame) ---
            show_bboxes = control.get(
                "ShowAllDetectedFacesBBoxToggle", False
            ) or control.get("ShowByteTrackBBoxToggle", False)

            if len(target_faces_snapshot) == 0 and not show_bboxes:
                bboxes = np.empty((0, 4), dtype=np.float32)
                kpss_5 = np.empty((0, 5, 2), dtype=np.float32)
                kpss = np.empty((0, 68, 2), dtype=np.float32)
            else:
                bboxes, kpss_5, kpss = self.models_processor.run_detect(
                    img,
                    control.get("DetectorModelSelection", "RetinaFace"),
                    max_num=int(control.get("MaxFacesToDetectSlider", 20)),
                    score=control.get("DetectorScoreSlider", 50) / 100.0,
                    input_size=detector_input_size_from_control(control),
                    use_landmark_detection=use_landmark,
                    landmark_detect_mode=landmark_mode,
                    landmark_score=control.get("LandmarkDetectScoreSlider", 50) / 100.0,
                    from_points=from_points,
                    rotation_angles=[0]
                    if not control.get("AutoRotationToggle", False)
                    else [0, 90, 180, 270],
                    use_mean_eyes=control.get("LandmarkMeanEyesToggle", False),
                    previous_detections=None,
                    bypass_bytetrack=_bypass_bt_std,
                    out_track_ids=_local_out_track,
                )
                if _sequential_match_active and _local_out_track is not None:
                    std_detect_track_ids = _local_out_track

            # Single-frame preview and VR180 detect here instead of in the feeder,
            # which leaves ``precomputed_bboxes`` empty. Lip-sync reads that, so
            # while paused it saw no face and skipped every frame — exactly when a
            # user is trying to judge a slider.
            self._detected_bboxes = bboxes
            self._detected_kpss = kpss
            self._detected_kpss_5 = kpss_5

            # STEP 2: Smart Double-Scan for 203 points (fallback path only)
            kpss_203 = None
            if requires_203:
                if use_landmark and landmark_mode == "203":
                    kpss_203 = kpss
                else:
                    # Landmark-only on pass-1 boxes (same as feeder) — avoid a second
                    # full detector pass when MuseTalk forced 68 / other dense modes.
                    if isinstance(bboxes, np.ndarray) and bboxes.shape[0] > 0:
                        aligned_kpss_203 = np.zeros(
                            (bboxes.shape[0], 203, 2), dtype=np.float32
                        )
                        use_mean_eyes = bool(
                            control.get("LandmarkMeanEyesToggle", False)
                        )
                        for i, box in enumerate(bboxes):
                            kps5_i = None
                            if isinstance(kpss_5, np.ndarray) and kpss_5.shape[0] > i:
                                kps5_i = kpss_5[i]
                            _, lm_203, _ = self.models_processor.run_detect_landmark(
                                img,
                                box,
                                kps5_i,
                                detect_mode="203",
                                score=0.5,
                                from_points=bool(from_points and kps5_i is not None),
                                use_mean_eyes=use_mean_eyes,
                            )
                            if (
                                isinstance(lm_203, np.ndarray)
                                and lm_203.ndim == 2
                                and lm_203.shape[0] == 203
                            ):
                                aligned_kpss_203[i] = lm_203
                        kpss_203 = aligned_kpss_203
                    else:
                        kpss_203 = np.empty((0, 203, 2), dtype=np.float32)

            # Match feeder: duplicate primary 203 landmarks into kpss_203 when requires_203
            # was false (e.g. only Auto Mouth on a face card not visible to feeder snapshot).
            if (
                kpss_203 is None
                and use_landmark
                and str(landmark_mode) == "203"
                and isinstance(kpss, np.ndarray)
                and kpss.ndim == 3
                and kpss.shape[0] > 0
                and kpss.shape[1] == 203
                and isinstance(bboxes, np.ndarray)
                and bboxes.shape[0] == kpss.shape[0]
            ):
                kpss_203 = kpss

        if perf_stages is not None:
            perf_stages.mark("std_detect_feeder_or_fallback")

        # Lip-sync here, with the detection in hand, so the swap reads a frame whose
        # mouth already matches the audio and re-imposes identity on top of it.
        img = self._musetalk_apply_before_swap(img, control)
        if perf_stages is not None:
            perf_stages.mark("musetalk_preswap")

        _rec_sim = str("Auto")
        _recognition_arc_model = self._arc_model_for_detected_embeddings(control)
        _use_recognition_cache = (
            self.is_pool_worker
            and self.video_processor.file_type == "video"
            and self.frame_number > 0
            and not _env_flag("VISIOMASTER_DISABLE_RECOG_CACHE")
            and not control.get("AutoRotationToggle", False)
        )

        if (
            isinstance(kpss_5, np.ndarray)
            and kpss_5.shape[0] > 0
            or isinstance(kpss_5, list)
            and len(kpss_5) > 0
        ):
            _arcface_batch_on = control.get("ArcFaceBatchInferenceToggle", True)
            _work_faces: list[dict[str, Any]] = []
            if std_detect_track_ids is not None and len(std_detect_track_ids) != len(
                kpss_5
            ):
                std_detect_track_ids = None
            for i in range(len(kpss_5)):
                _bbox_i = bboxes[i]
                if not is_detected_face_eligible_for_matching(
                    kpss_5[i], _bbox_i, self._MIN_FACE_PIXELS
                ):
                    continue  # too small to produce meaningful swap
                _row_tid = -1
                if std_detect_track_ids is not None and i < len(std_detect_track_ids):
                    _row_tid = int(std_detect_track_ids[i])
                face_emb: np.ndarray | None = None
                if _use_recognition_cache:
                    _cached_emb = self.video_processor.try_reuse_recognition_embedding(
                        self.frame_number,
                        i,
                        _bbox_i,
                        kpss_5[i],
                        _recognition_arc_model,
                        _rec_sim,
                        track_id=_row_tid,
                    )
                    if _cached_emb is not None:
                        face_emb = _cached_emb
                        self.video_processor.store_recognition_embedding(
                            self.frame_number,
                            i,
                            _bbox_i,
                            kpss_5[i],
                            _cached_emb,
                            _recognition_arc_model,
                            _rec_sim,
                            track_id=_row_tid,
                            counted_as_fresh_arcface=False,
                        )
                kps_all_i = kpss[i] if kpss is not None and i < len(kpss) else None
                kps_203_i = (
                    kpss_203[i] if kpss_203 is not None and i < len(kpss_203) else None
                )
                _work_faces.append(
                    {
                        "i": i,
                        "bbox": _bbox_i,
                        "kps_5": kpss_5[i],
                        "kps_all": kps_all_i,
                        "kps_203": kps_203_i,
                        "embedding": face_emb,
                        "track_id": _row_tid,
                    }
                )

            _need_emb = [w for w in _work_faces if w["embedding"] is None]
            # Lazy track reuse must run on *all* faces still missing an embedding before
            # applying the per-frame ArcFace cap; otherwise capped-out faces never get
            # lazy reuse and reach swap with embedding=None (Inswapper needs t_e).
            _lazy_iv = int(
                control.get("PerformanceRecognitionLazyArcFaceIntervalSlider", 1) or 1
            )
            if _need_emb:
                try:
                    _stride_iv = int(
                        control.get("PerformanceMatchedTrackArcfaceStrideSlider", 1)
                        or 1
                    )
                except (TypeError, ValueError):
                    _stride_iv = 1
                _stride_iv = max(1, min(16, _stride_iv))
                try:
                    _mt_mem = int(
                        control.get(
                            "PerformanceRecognitionMatchedTrackMemorySlider", 48
                        )
                        or 48
                    )
                except (TypeError, ValueError):
                    _mt_mem = 48
                _mt_mem = max(8, min(180, _mt_mem))

                _still_need = []
                for w in _need_emb:
                    _tid = int(w.get("track_id", -1))
                    _lazy_e = None
                    if _lazy_iv > 1 and _tid >= 0:
                        _lazy_e = self.video_processor.try_lazy_arcface_track_embedding(
                            self.frame_number,
                            _tid,
                            _recognition_arc_model,
                            _rec_sim,
                            _lazy_iv,
                        )
                    if _lazy_e is None and _stride_iv > 1 and _tid >= 0:
                        _lazy_e = self.video_processor.try_matched_track_stride_reuse(
                            self.frame_number,
                            _tid,
                            _recognition_arc_model,
                            _rec_sim,
                            _stride_iv,
                            max_match_age_frames=_mt_mem,
                        )
                    if _lazy_e is not None:
                        w["embedding"] = _lazy_e
                        # Always persist track LRU (ByteTrack lazy / stale reuse) even when
                        # frame-index recognition cache is off (webcam/screen, frame 0).
                        self.video_processor.store_recognition_embedding(
                            self.frame_number,
                            int(w["i"]),
                            w["bbox"],
                            w["kps_5"],
                            _lazy_e,
                            _recognition_arc_model,
                            _rec_sim,
                            track_id=_tid,
                            counted_as_fresh_arcface=False,
                        )
                        continue
                    _still_need.append(w)
                _need_emb = _still_need

            _arcface_cap = int(
                control.get("PerformanceRecognitionMaxArcFacePerFrameSlider", 0) or 0
            )
            if _arcface_cap > 0 and len(_need_emb) > _arcface_cap:
                _iw = float(img.shape[-1])
                _ih = float(img.shape[-2])
                _icx = 0.5 * _iw
                _icy = 0.5 * _ih
                try:
                    _wcent = (
                        float(control.get("PerformanceArcFaceCenterBiasSlider", 0) or 0)
                        / 100.0
                    )
                except (TypeError, ValueError):
                    _wcent = 0.0
                try:
                    _wmt = (
                        float(
                            control.get("PerformanceArcFaceMatchedTrackBoostSlider", 0)
                            or 0
                        )
                        / 100.0
                    )
                except (TypeError, ValueError):
                    _wmt = 0.0
                try:
                    _mt_mem_cap = int(
                        control.get(
                            "PerformanceRecognitionMatchedTrackMemorySlider", 48
                        )
                        or 48
                    )
                except (TypeError, ValueError):
                    _mt_mem_cap = 48
                _mt_mem_cap = max(8, min(180, _mt_mem_cap))
                with self.video_processor._recognition_cache_lock:
                    _match_snap = dict(
                        self.video_processor._recognition_track_last_matched_frame
                    )
                _fn = int(self.frame_number)

                def _arcface_priority(w: dict[str, Any]) -> float:
                    bw = max(0.0, float(w["bbox"][2]) - float(w["bbox"][0]))
                    bh = max(0.0, float(w["bbox"][3]) - float(w["bbox"][1]))
                    area = bw * bh
                    if _wcent <= 0.0 or _iw < 2.0 or _ih < 2.0:
                        base = area
                    else:
                        cx = 0.5 * (float(w["bbox"][0]) + float(w["bbox"][2]))
                        cy = 0.5 * (float(w["bbox"][1]) + float(w["bbox"][3]))
                        nd = math.hypot((cx - _icx) / _iw, (cy - _icy) / _ih)
                        cbonus = max(0.0, 1.0 - 2.0 * nd)
                        base = area * (1.0 + _wcent * cbonus)
                    if _wmt > 0.0:
                        tid = int(w.get("track_id", -1))
                        if tid >= 0:
                            lm = _match_snap.get(tid)
                            if lm is not None and _fn - int(lm) <= _mt_mem_cap:
                                base *= 1.0 + _wmt
                    return base

                _need_emb.sort(key=_arcface_priority, reverse=True)
                _need_emb = _need_emb[:_arcface_cap]

            if _need_emb:
                _batch_ok = False
                if _arcface_batch_on and len(_need_emb) >= 1:
                    _kpsl = [w["kps_5"] for w in _need_emb]
                    with nvtx_range("VisoMaster/worker/arcface_batch"):
                        _batched = self.models_processor.run_recognize_direct_batch(
                            img,
                            _kpsl,
                            _rec_sim,
                            _recognition_arc_model,
                        )
                    if _batched is not None and len(_batched) == len(_need_emb):
                        _batch_ok = all(x is not None for x in _batched)
                        if _batch_ok:
                            for _w, _e in zip(_need_emb, _batched):
                                _w["embedding"] = _e
                                if _e is not None:
                                    self.video_processor.store_recognition_embedding(
                                        self.frame_number,
                                        int(_w["i"]),
                                        _w["bbox"],
                                        _w["kps_5"],
                                        _e,
                                        _recognition_arc_model,
                                        _rec_sim,
                                        track_id=int(_w.get("track_id", -1)),
                                    )
                if not _batch_ok:
                    for _w in _need_emb:
                        if _w["embedding"] is not None:
                            continue
                        _e2, _ = self.models_processor.run_recognize_direct(
                            img,
                            _w["kps_5"],
                            _rec_sim,
                            _recognition_arc_model,
                        )
                        _w["embedding"] = _e2
                        if _e2 is not None:
                            self.video_processor.store_recognition_embedding(
                                self.frame_number,
                                int(_w["i"]),
                                _w["bbox"],
                                _w["kps_5"],
                                _e2,
                                _recognition_arc_model,
                                _rec_sim,
                                track_id=int(_w.get("track_id", -1)),
                            )

            for _w in _work_faces:
                if _w["embedding"] is not None:
                    continue
                _ftid = int(_w.get("track_id", -1))
                if _ftid < 0:
                    continue
                _stale = self.video_processor.get_track_last_embedding_if_any(
                    _ftid,
                    _recognition_arc_model,
                    _rec_sim,
                )
                if _stale is not None:
                    _w["embedding"] = _stale
                    self.video_processor.store_recognition_embedding(
                        self.frame_number,
                        int(_w["i"]),
                        _w["bbox"],
                        _w["kps_5"],
                        _stale,
                        _recognition_arc_model,
                        _rec_sim,
                        track_id=_ftid,
                        counted_as_fresh_arcface=False,
                    )

            # ArcFace cap can skip faces; webcam/screen had no track cache if stores were
            # gated — force one recognize per face still missing t_e before swap/match.
            for _w in _work_faces:
                if _w["embedding"] is not None:
                    continue
                _e_em, _ = self.models_processor.run_recognize_direct(
                    img,
                    _w["kps_5"],
                    _rec_sim,
                    _recognition_arc_model,
                )
                _w["embedding"] = _e_em
                if _e_em is not None:
                    self.video_processor.store_recognition_embedding(
                        self.frame_number,
                        int(_w["i"]),
                        _w["bbox"],
                        _w["kps_5"],
                        _e_em,
                        _recognition_arc_model,
                        _rec_sim,
                        track_id=int(_w.get("track_id", -1)),
                    )

            _rr_pre = self.precomputed_rr_input_indices
            for _w in _work_faces:
                _entry: dict[str, Any] = {
                    "kps_5": _w["kps_5"],
                    "kps_all": _w["kps_all"],
                    "kps_203": _w.get("kps_203"),
                    "embedding": _w["embedding"],
                    "bbox": _w["bbox"],
                    "track_id": int(_w.get("track_id", -1)),
                    "original_face": None,
                    "swap_mask": None,
                    "matched_target": None,
                }
                _det_i = int(_w["i"])
                if (
                    _rr_pre is not None
                    and _det_i < len(_rr_pre)
                    and int(_rr_pre[_det_i]) >= 0
                ):
                    _entry["_rr_input_idx"] = int(_rr_pre[_det_i])
                det_faces_data_for_display.append(_entry)

        if perf_stages is not None:
            perf_stages.mark("std_recognize")

        self._annotate_detected_gender_appearance(
            img,
            det_faces_data_for_display,
            control,
            swap_or_edit_active=(
                swap_button_is_checked_global or edit_button_is_checked_global
            ),
        )
        self._annotate_yawnet_degrees(img, det_faces_data_for_display, control)

        if _sequential_match_active and _checked_inputs_ordered:
            _need_rr_apply = self.precomputed_rr_input_indices is None
            if not _need_rr_apply:
                for _ff in det_faces_data_for_display:
                    if _ff.get("_rr_input_idx") is None:
                        _need_rr_apply = True
                        break
            if _need_rr_apply:
                self._apply_sequential_rotate_temporal_alignment(
                    det_faces_data_for_display,
                    _checked_inputs_ordered,
                    self.frame_number,
                    (int(img.shape[-1]), int(img.shape[-2])),
                    memory_without_tracking=control.get(
                        "SequentialStabilizeWithoutTrackingToggle", True
                    ),
                    assignment_mode=_rr_assignment_mode,
                    pinned_input_indices=pinned_indices_from_checked(
                        _checked_inputs_ordered
                    ),
                )

        # Swapping / Editing Loop
        if det_faces_data_for_display:
            with self.lock:
                _default_params_swap_loop = dict(
                    self.main_window.default_parameters.data
                )
            # Reuse source-side emap/swap latents when the same input embedding + model
            # applies to several detections on this frame (one source → N faces).
            _source_latent_cache: dict[tuple[int, str], torch.Tensor] = {}
            if control["SwapOnlyBestMatchEnableToggle"]:
                # --- Branch: Swap Only Best Match ---
                # FW-RACE-01: iterate the snapshot, not the live dict
                for _, target_face in target_faces_snapshot.items():
                    if stop_event.is_set():
                        break

                    # FW-ROBUST-04: use .get() with default_parameters as fallback
                    _default_params = _default_params_swap_loop
                    # FIX: Force face_id as string to prevent silent parameter fallback
                    face_id_str = str(target_face.face_id)
                    params = ParametersDict(
                        self.parameters.get(face_id_str, _default_params),
                        _default_params,
                    )
                    best_fface, best_score = None, -1.0

                    for fface in det_faces_data_for_display:
                        if self._skip_face_for_gender_filter(fface, control):
                            continue
                        # FW-BUG-09: pass snapshot; cache result on fface for downstream reuse
                        tgt, tgt_params, score = self._find_best_target_match(
                            fface["embedding"], control, target_faces_snapshot
                        )
                        fface["matched_target"] = tgt
                        if tgt and tgt.face_id == target_face.face_id:
                            _th_ob = coerce_similarity_threshold(
                                tgt_params["SimilarityThresholdSlider"],
                                _default_params,
                            )
                            if score >= _th_ob and score > best_score:
                                best_score = score
                                best_fface = fface

                    if best_fface is not None and (
                        swap_button_is_checked_global or edit_button_is_checked_global
                    ):
                        _best_tid = int(best_fface.get("track_id", -1))
                        if _best_tid >= 0:
                            self.video_processor.note_track_matched_for_recognition(
                                _best_tid, self.frame_number
                            )
                        denoiser_on = (
                            control.get(
                                "DenoiserUNetEnableBeforeRestorersToggle", False
                            )
                            or control.get("DenoiserAfterFirstRestorerToggle", False)
                            or control.get("DenoiserAfterRestorersToggle", False)
                        )
                        if (
                            denoiser_on
                            and target_face.assigned_kv_map is None
                            and target_face.assigned_input_faces
                        ):
                            with self.models_processor.model_lock:
                                if (
                                    target_face.assigned_kv_map is None
                                ):  # Double Check inside lock
                                    target_face.calculate_assigned_input_embedding()

                        # --- MORPHING: Swap Only Best Match ---
                        source_kps = None
                        if target_face:
                            if target_face.assigned_input_faces:
                                first_input_id = list(
                                    target_face.assigned_input_faces.keys()
                                )[0]
                                store = target_face.assigned_input_faces[first_input_id]
                                source_kps = store.get("kps_5")
                            elif (
                                hasattr(target_face, "assigned_merged_embeddings")
                                and target_face.assigned_merged_embeddings
                            ):
                                first_embed_id = list(
                                    target_face.assigned_merged_embeddings.keys()
                                )[0]
                                store = target_face.assigned_merged_embeddings[
                                    first_embed_id
                                ]
                                source_kps = store.get("kps_5")

                        best_fface["kps_5"] = keypoints_adjustments(
                            best_fface["kps_5"],
                            cast(dict, params),
                            source_kps=source_kps,  # type: ignore[arg-type]
                        )

                        s_e = None
                        arcface_model = self.models_processor.get_arcface_model(
                            params["SwapModelSelection"]
                        )
                        if (
                            swap_button_is_checked_global
                            and params["SwapModelSelection"] != "DeepFaceLive (DFM)"
                        ):
                            _reaging_on = params.get("FaceReagingEnableToggle", False)
                            _aged_emb = getattr(target_face, "aged_input_embedding", {})
                            s_e = self._resolve_swap_source_embedding(
                                target_face,
                                arcface_model,
                                control,
                                reaging_on=bool(_reaging_on and _aged_emb),
                                aged_embedding=_aged_emb
                                if _reaging_on and _aged_emb
                                else None,
                            )

                        # --- Early Exit for No-Op Swaps ---
                        _is_dfm = params["SwapModelSelection"] == "DeepFaceLive (DFM)"
                        _has_input = (s_e is not None) or _is_dfm
                        _force_swap = control.get("ForceSwapToggle", True)
                        if (
                            not _has_input
                            and not edit_button_is_checked_global
                            and not _force_swap
                        ):
                            continue

                        _aged_kv = getattr(target_face, "aged_kv_map", None)
                        _reaging_kv = (
                            _aged_kv
                            if params.get("FaceReagingEnableToggle", False)
                            and _aged_kv is not None
                            else target_face.assigned_kv_map
                        )
                        _params_for_swap_a = self._apply_auto_mouth(
                            cast(dict, params),
                            target_face,
                            face_bbox=best_fface["bbox"],
                        )
                        _params_for_swap_a = iris_color.prepare_parameters(
                            _params_for_swap_a, target_face, self
                        )
                        _bs112_best, _uf256_best = (
                            self._swapper_source_images_if_needed(
                                params,
                                swap_button_is_checked_global,
                                target_face=target_face,
                            )
                        )
                        try:
                            (
                                img,
                                best_fface["original_face"],
                                best_fface["swap_mask"],
                            ) = self.swap_core(
                                img,
                                best_fface["kps_5"],
                                best_fface["kps_all"],
                                kps_203=best_fface.get("kps_203"),
                                s_e=s_e,
                                t_e=target_face.get_embedding(arcface_model),
                                parameters=_params_for_swap_a,
                                control=control,
                                dfm_model_name=params["DFMModelSelection"],
                                kv_map=_reaging_kv,
                                source_latent_cache=_source_latent_cache,
                                blendswap_source_rgb112=_bs112_best,
                                uniface_source_rgb256=_uf256_best,
                                swapper_autores_track_id=int(
                                    best_fface.get("track_id", -1)
                                ),
                                face_restorer_param_bucket_id=self._face_restorer_param_bucket_id(
                                    face_id_str=face_id_str
                                ),
                                yawnet_deg=best_fface.get("yawnet_deg"),
                            )
                            if edit_button_is_checked_global and any(
                                params[f]
                                for f in (
                                    "FaceMakeupEnableToggle",
                                    "HairMakeupEnableToggle",
                                    "EyeBrowsMakeupEnableToggle",
                                    "LipsMakeupEnableToggle",
                                )
                            ):
                                kps_for_makeup_best = (
                                    best_fface.get("kps_203")
                                    if best_fface.get("kps_203") is not None
                                    else best_fface.get("kps_5")
                                )
                                img = self.frame_edits.swap_edit_face_core_makeup(
                                    img, kps_for_makeup_best, params.data, control
                                )
                        except Exception as e:
                            print(
                                f"[ERROR] Standard mode swap_core failed for best face: {e}"
                            )
                            self._recover_from_swap_oom(e)
                            continue  # Ignore this face but save the frame

            else:
                # --- Branch: Swap All Matches ---
                _params_rr_rotate: ParametersDict | None = None
                if _sequential_match_active:
                    _params_rr_rotate = self._parameters_for_input_rotate_mode()

                _plane_batch_specs: list[dict] = []
                _plane_batch_snap: torch.Tensor | None = None
                _plane_batch_kind: str | None = None

                for det_index, fface in enumerate(det_faces_data_for_display):
                    if stop_event.is_set():
                        break

                    if self._skip_face_for_gender_filter(fface, control):
                        continue

                    if _sequential_match_active:
                        if _plane_batch_specs:
                            img = self._flush_plane_swap_all_batch(
                                img,
                                _plane_batch_specs,
                                _plane_batch_snap,
                                _source_latent_cache,
                                edit_button_is_checked_global,
                            )
                        _plane_batch_snap = None
                        _plane_batch_kind = None
                        fface["matched_target"] = None
                        if not _checked_inputs_ordered:
                            continue
                        _n_in_rr = len(_checked_inputs_ordered)
                        _rr_slot = fface.get("_rr_input_idx", None)
                        if _rr_slot is None:
                            _rr_slot = det_index % _n_in_rr
                        _rr_effective = (
                            int(_rr_slot) + _rr_input_rotate_offset
                        ) % _n_in_rr
                        in_btn = _checked_inputs_ordered[_rr_effective]
                        params_rr = cast(ParametersDict, _params_rr_rotate)
                        denoiser_on_rr = (
                            control.get(
                                "DenoiserUNetEnableBeforeRestorersToggle", False
                            )
                            or control.get("DenoiserAfterFirstRestorerToggle", False)
                            or control.get("DenoiserAfterRestorersToggle", False)
                        )
                        _kv_rr = None
                        if denoiser_on_rr:
                            if getattr(in_btn, "kv_map", None) is None:
                                with (
                                    self.main_window.models_processor.kv_extraction_lock
                                ):
                                    if getattr(in_btn, "kv_map", None) is None:
                                        try:
                                            from PIL import Image

                                            _crop_bgr = in_btn.cropped_face
                                            if (
                                                _crop_bgr is not None
                                                and _crop_bgr.size > 0
                                            ):
                                                pil_img = Image.fromarray(
                                                    _crop_bgr[..., ::-1]
                                                )
                                                if pil_img.size != (512, 512):
                                                    pil_img = pil_img.resize(
                                                        (512, 512),
                                                        Image.Resampling.LANCZOS,
                                                    )
                                                in_btn.kv_map = self.models_processor.get_kv_map_for_face(
                                                    pil_img
                                                )
                                            else:
                                                in_btn.kv_map = {}
                                        except Exception as _e_kv:
                                            print(
                                                f"[ERROR] KV map for input face: {_e_kv}"
                                            )
                                            in_btn.kv_map = {}
                            _kv_rr = getattr(in_btn, "kv_map", None)

                        _mouth_holder = fface.get("_input_rr_mouth_holder")
                        if _mouth_holder is None:
                            _mouth_holder = SimpleNamespace()
                            fface["_input_rr_mouth_holder"] = _mouth_holder

                        fface["kps_5"] = keypoints_adjustments(
                            fface["kps_5"], params_rr, source_kps=None
                        )
                        arcface_model_rr = self.models_processor.get_arcface_model(
                            params_rr["SwapModelSelection"]
                        )
                        s_e_rr = None
                        if (
                            swap_button_is_checked_global
                            and params_rr["SwapModelSelection"] != "DeepFaceLive (DFM)"
                        ):
                            s_e_rr = in_btn.get_embedding(arcface_model_rr)
                            if s_e_rr is not None and (
                                not isinstance(s_e_rr, np.ndarray)
                                or s_e_rr.size == 0
                                or np.isnan(s_e_rr).any()
                            ):
                                s_e_rr = None

                        _params_swap_rr = self._apply_auto_mouth(
                            cast(dict, params_rr),
                            _mouth_holder,
                            face_bbox=fface["bbox"],
                        )
                        _params_swap_rr = iris_color.prepare_parameters(
                            _params_swap_rr, None, self, input_card=in_btn
                        )
                        _t_e_rr = fface.get("embedding")
                        if not isinstance(_t_e_rr, np.ndarray) or _t_e_rr.size == 0:
                            _t_e_rr = None

                        if (
                            swap_button_is_checked_global
                            or edit_button_is_checked_global
                        ):
                            _bs112_rr, _uf256_rr = (
                                self._swapper_source_images_if_needed(
                                    params_rr,
                                    swap_button_is_checked_global,
                                    input_face=in_btn,
                                )
                            )
                            try:
                                img, fface["original_face"], fface["swap_mask"] = (
                                    self.swap_core(
                                        img,
                                        fface["kps_5"],
                                        fface["kps_all"],
                                        s_e=s_e_rr,
                                        t_e=_t_e_rr,
                                        parameters=_params_swap_rr,
                                        control=control,
                                        dfm_model_name=params_rr["DFMModelSelection"],
                                        kv_map=_kv_rr,
                                        source_latent_cache=_source_latent_cache,
                                        blendswap_source_rgb112=_bs112_rr,
                                        uniface_source_rgb256=_uf256_rr,
                                        swapper_autores_track_id=int(
                                            fface.get("track_id", -1)
                                        ),
                                        face_restorer_param_bucket_id=self._face_restorer_param_bucket_id(
                                            stable_object=in_btn
                                        ),
                                        yawnet_deg=fface.get("yawnet_deg"),
                                    )
                                )
                                if edit_button_is_checked_global and any(
                                    params_rr[f]
                                    for f in (
                                        "FaceMakeupEnableToggle",
                                        "HairMakeupEnableToggle",
                                        "EyeBrowsMakeupEnableToggle",
                                        "LipsMakeupEnableToggle",
                                    )
                                ):
                                    img = self.frame_edits.swap_edit_face_core_makeup(
                                        img,
                                        fface["kps_all"],
                                        params_rr.data,
                                        control,
                                    )
                                _rtid = int(fface.get("track_id", -1))
                                if _rtid >= 0:
                                    self.video_processor.note_track_matched_for_recognition(
                                        _rtid, self.frame_number
                                    )
                            except Exception as e:
                                print(
                                    f"[ERROR] Standard mode swap_core failed "
                                    f"(input rotate): {e}"
                                )
                                self._recover_from_swap_oom(e)
                                continue
                        continue

                    # --- Similarity match (default Swap All) ---
                    best_target, params, match_score = self._find_best_target_match(
                        fface["embedding"], control, target_faces_snapshot
                    )
                    fface["matched_target"] = best_target
                    _thr_swap_all = (
                        coerce_similarity_threshold(
                            params["SimilarityThresholdSlider"],
                            _default_params_swap_loop,
                        )
                        if params is not None
                        else -1.0
                    )
                    _passes_thr = (
                        best_target is not None
                        and params is not None
                        and match_score >= _thr_swap_all
                    )
                    if best_target and _passes_thr:
                        _mtid = int(fface.get("track_id", -1))
                        if _mtid >= 0:
                            self.video_processor.note_track_matched_for_recognition(
                                _mtid, self.frame_number
                            )

                    if _passes_thr and (
                        swap_button_is_checked_global or edit_button_is_checked_global
                    ):
                        denoiser_on = (
                            control.get(
                                "DenoiserUNetEnableBeforeRestorersToggle", False
                            )
                            or control.get("DenoiserAfterFirstRestorerToggle", False)
                            or control.get("DenoiserAfterRestorersToggle", False)
                        )
                        if (
                            denoiser_on
                            and best_target.assigned_kv_map is None
                            and best_target.assigned_input_faces
                        ):
                            with self.models_processor.model_lock:
                                if (
                                    best_target.assigned_kv_map is None
                                ):  # Double Check inside lock
                                    best_target.calculate_assigned_input_embedding()

                        # --- MORPHING: Branch Swap All Matches ---
                        source_kps = None
                        if best_target:
                            if best_target.assigned_input_faces:
                                first_input_id = list(
                                    best_target.assigned_input_faces.keys()
                                )[0]
                                store = best_target.assigned_input_faces[first_input_id]
                                source_kps = store.get("kps_5")
                            elif (
                                hasattr(best_target, "assigned_merged_embeddings")
                                and best_target.assigned_merged_embeddings
                            ):
                                first_embed_id = list(
                                    best_target.assigned_merged_embeddings.keys()
                                )[0]
                                store = best_target.assigned_merged_embeddings[
                                    first_embed_id
                                ]
                                source_kps = store.get("kps_5")

                        fface["kps_5"] = keypoints_adjustments(
                            fface["kps_5"], params, source_kps=source_kps
                        )

                        arcface_model = self.models_processor.get_arcface_model(
                            params["SwapModelSelection"]
                        )
                        s_e = None
                        if (
                            swap_button_is_checked_global
                            and params["SwapModelSelection"] != "DeepFaceLive (DFM)"
                        ):
                            _reaging_on = params.get("FaceReagingEnableToggle", False)
                            _aged_emb_bt = getattr(
                                best_target, "aged_input_embedding", {}
                            )
                            s_e = self._resolve_swap_source_embedding(
                                best_target,
                                arcface_model,
                                control,
                                reaging_on=bool(_reaging_on and _aged_emb_bt),
                                aged_embedding=_aged_emb_bt
                                if _reaging_on and _aged_emb_bt
                                else None,
                            )

                        # --- Early Exit for No-Op Swaps ---
                        _is_dfm = params["SwapModelSelection"] == "DeepFaceLive (DFM)"
                        _has_input = (s_e is not None) or _is_dfm
                        _force_swap = control.get("ForceSwapToggle", True)
                        if (
                            not _has_input
                            and not edit_button_is_checked_global
                            and not _force_swap
                        ):
                            continue

                        _aged_kv_bt = getattr(best_target, "aged_kv_map", None)
                        _reaging_kv = (
                            _aged_kv_bt
                            if params.get("FaceReagingEnableToggle", False)
                            and _aged_kv_bt is not None
                            else best_target.assigned_kv_map
                        )
                        _params_for_swap_b = self._apply_auto_mouth(
                            cast(dict, params),
                            best_target,
                            face_bbox=fface["bbox"],
                        )
                        _params_for_swap_b = iris_color.prepare_parameters(
                            _params_for_swap_b, best_target, self
                        )
                        _bs112_sa, _uf256_sa = self._swapper_source_images_if_needed(
                            params,
                            swap_button_is_checked_global,
                            target_face=best_target,
                        )
                        bk = self._plane_multi_face_batch_key(
                            cast(dict, _params_for_swap_b),
                            control,
                            swap_button_is_checked_global,
                            s_e,
                        )
                        if bk:
                            if _plane_batch_specs and _plane_batch_kind != bk:
                                img = self._flush_plane_swap_all_batch(
                                    img,
                                    _plane_batch_specs,
                                    _plane_batch_snap,
                                    _source_latent_cache,
                                    edit_button_is_checked_global,
                                )
                                _plane_batch_snap = None
                            _plane_batch_kind = bk
                            if _plane_batch_snap is None:
                                _plane_batch_snap = img.detach().clone()
                            _plane_batch_specs.append(
                                {
                                    "det_index": det_index,
                                    "fface": fface,
                                    "kps_5": fface["kps_5"],
                                    "kps_all": fface["kps_all"],
                                    "s_e": s_e,
                                    "t_e": best_target.get_embedding(arcface_model),
                                    "parameters": _params_for_swap_b,
                                    "control": control,
                                    "kv_map": _reaging_kv,
                                    "blendswap_src112": _bs112_sa,
                                    "uniface_src256": _uf256_sa,
                                    "swap_tid": int(fface.get("track_id", -1)),
                                    "face_restorer_bucket_id": self._face_restorer_param_bucket_id(
                                        target_face=best_target
                                    ),
                                    "yawnet_deg": fface.get("yawnet_deg"),
                                }
                            )
                            continue
                        if _plane_batch_specs:
                            img = self._flush_plane_swap_all_batch(
                                img,
                                _plane_batch_specs,
                                _plane_batch_snap,
                                _source_latent_cache,
                                edit_button_is_checked_global,
                            )
                        _plane_batch_snap = None
                        _plane_batch_kind = None
                        try:
                            img, fface["original_face"], fface["swap_mask"] = (
                                self.swap_core(
                                    img,
                                    fface["kps_5"],
                                    fface["kps_all"],
                                    kps_203=fface.get("kps_203"),
                                    s_e=s_e,
                                    t_e=best_target.get_embedding(arcface_model),
                                    parameters=_params_for_swap_b,
                                    control=control,
                                    dfm_model_name=params["DFMModelSelection"],
                                    kv_map=_reaging_kv,
                                    source_latent_cache=_source_latent_cache,
                                    blendswap_source_rgb112=_bs112_sa,
                                    uniface_source_rgb256=_uf256_sa,
                                    swapper_autores_track_id=int(
                                        fface.get("track_id", -1)
                                    ),
                                    face_restorer_param_bucket_id=self._face_restorer_param_bucket_id(
                                        target_face=best_target
                                    ),
                                    yawnet_deg=fface.get("yawnet_deg"),
                                )
                            )
                            if edit_button_is_checked_global and any(
                                params[f]
                                for f in (
                                    "FaceMakeupEnableToggle",
                                    "HairMakeupEnableToggle",
                                    "EyeBrowsMakeupEnableToggle",
                                    "LipsMakeupEnableToggle",
                                )
                            ):
                                kps_for_makeup = (
                                    fface.get("kps_203")
                                    if fface.get("kps_203") is not None
                                    else fface.get("kps_5")
                                )
                                img = self.frame_edits.swap_edit_face_core_makeup(
                                    img, kps_for_makeup, params.data, control
                                )
                        except Exception as e:
                            print(
                                f"[ERROR] Standard mode swap_core failed for a face: {e}"
                            )
                            self._recover_from_swap_oom(e)
                            continue

                if _plane_batch_specs:
                    img = self._flush_plane_swap_all_batch(
                        img,
                        _plane_batch_specs,
                        _plane_batch_snap,
                        _source_latent_cache,
                        edit_button_is_checked_global,
                    )
                    _plane_batch_kind = None

        if perf_stages is not None:
            perf_stages.mark("std_swap_edit")

        # Undo Rotation / Scaling
        if control["ManualRotationEnableToggle"]:
            img = v2.functional.rotate(
                img,
                angle=-control["ManualRotationAngleSlider"],
                interpolation=v2.InterpolationMode.BILINEAR,
                expand=True,
            )
        if scale_applied:
            # FW-QUAL-11: use renamed img_h/img_w variables
            # FW-PERF-08 / FW-MEM-02: LRU-bounded cache for the scale-back transform.
            _down_key = (img_h, img_w, self.interpolation_scaleback, False)
            if _down_key in self._resize_cache:
                self._resize_cache.move_to_end(_down_key)
            else:
                if len(self._resize_cache) >= self._RESIZE_CACHE_MAX:
                    self._resize_cache.popitem(last=False)
                self._resize_cache[_down_key] = v2.Resize(
                    (img_h, img_w),
                    interpolation=self.interpolation_scaleback,
                    antialias=False,
                )
            img = self._resize_cache[_down_key](img)

        if perf_stages is not None:
            perf_stages.mark("std_undo_resize")

        if control.get("FaceAntiFlickerEnableToggle", False) and not control.get(
            "ManualRotationEnableToggle", False
        ):
            # Swapped face boxes as fractions of the frame, for the ordered
            # anti-flicker pass in VideoProcessor.display_next_frame.
            _det_w, _det_h = (new_w, new_h) if scale_applied else (img_w, img_h)
            _af_boxes = []
            for _ff in det_faces_data_for_display:
                if _ff.get("original_face") is None:
                    continue
                _b = _ff.get("bbox")
                if _b is None or len(_b) < 4:
                    continue
                _af_boxes.append(
                    (
                        float(_b[0]) / _det_w,
                        float(_b[1]) / _det_h,
                        float(_b[2]) / _det_w,
                        float(_b[3]) / _det_h,
                    )
                )
            self._antiflicker_face_boxes = _af_boxes

        processed_tensor_rgb_uint8 = img

        # Face Detailer: magnify-and-restore small faces on the finished frame,
        # before debug overlays. Mask and compare views keep the raw swap output.
        if (
            control.get("FaceDetailerEnableToggle", False)
            and not self.is_view_face_mask
            and not self.is_view_face_compare
        ):
            try:
                processed_tensor_rgb_uint8 = self.models_processor.face_detailer.apply(
                    processed_tensor_rgb_uint8, control
                )
            except Exception as e:  # noqa: BLE001 - optional post-pass must not drop a frame
                print(f"[ERROR] Face detailer pass failed: {e}")

        # --- Overlays ---
        if control["ShowAllDetectedFacesBBoxToggle"] and det_faces_data_for_display:
            processed_tensor_rgb_uint8 = draw_bounding_boxes_on_detected_faces(
                processed_tensor_rgb_uint8, det_faces_data_for_display
            )

        if control.get("ShowByteTrackBBoxToggle", False) and det_faces_data_for_display:
            processed_tensor_rgb_uint8 = draw_bounding_boxes_on_detected_faces(
                processed_tensor_rgb_uint8,
                det_faces_data_for_display,
                color_rgb=[255, 165, 0],
            )

        if control["ShowLandmarksEnableToggle"] and det_faces_data_for_display:
            landmarks_data = self._resolve_landmarks_to_draw(
                det_faces_data_for_display, control
            )
            if landmarks_data:
                temp_permuted = processed_tensor_rgb_uint8.permute(1, 2, 0)
                temp_permuted = paint_landmarks_on_image(temp_permuted, landmarks_data)
                processed_tensor_rgb_uint8 = temp_permuted.permute(2, 0, 1)

        if (
            control.get("ShowYawNetRingToggle", False)
            and control.get("YawNetEnableToggle", False)
            and control.get("LandmarkDetectToggle", True)
            and det_faces_data_for_display
        ):
            processed_tensor_rgb_uint8 = draw_head_yaw_ring_on_faces(
                processed_tensor_rgb_uint8, det_faces_data_for_display
            )

        compare_mode_active = self.is_view_face_mask or self.is_view_face_compare
        if compare_mode_active and det_faces_data_for_display:
            processed_tensor_rgb_uint8 = self.get_compare_faces_image(
                processed_tensor_rgb_uint8, det_faces_data_for_display, control
            )

        if perf_stages is not None:
            perf_stages.mark("std_overlays_compare")

        return processed_tensor_rgb_uint8

    def _resolve_landmarks_to_draw(self, det_faces_data: list, control: dict) -> list:
        """
        Helper to determine which landmarks to draw and in what color based on matches.
        """
        _rotate_mode_params = None
        if swap_all_match_active(control):
            _rotate_mode_params = self._parameters_for_input_rotate_mode()

        landmarks_to_draw = []
        for fface_data in det_faces_data:
            # FW-BUG-09: use cached matched_target if available to avoid re-running match
            cached_tgt = fface_data.get("matched_target")
            if cached_tgt is not None:
                with self.lock:
                    _default_params = dict(self.main_window.default_parameters.data)
                _face_id_1 = getattr(cached_tgt, "face_id", None)
                face_specific: dict = cast(
                    dict,
                    self.parameters.get(str(_face_id_1), {})  # type: ignore[arg-type]
                    if _face_id_1 is not None
                    else {},
                )
                matched_params = ParametersDict(dict(face_specific), _default_params)
            else:
                if _rotate_mode_params is not None:
                    matched_params = _rotate_mode_params
                else:
                    _, matched_params, _ = self._find_best_target_match(
                        fface_data["embedding"], control
                    )
            if matched_params:
                # Use .get() safely in case the key doesn't exist yet
                use_adj = matched_params.get("LandmarksPositionAdjEnableToggle", False)

                kps_203 = fface_data.get("kps_203")
                kps_all = fface_data.get("kps_all")
                kps_5 = fface_data.get("kps_5")

                if use_adj:
                    # Manual Adjustment Mode: always force 5 points
                    keypoints = kps_5
                    kcolor = (255, 0, 0)  # BGR: Blue
                else:
                    # Smart Cascade: From most detailed to least detailed
                    if kps_all is not None and len(kps_all) > 5:
                        keypoints = kps_all
                        kcolor = (
                            0,
                            255,
                            255,
                        )  # BGR: Yellow (Standard dense model chosen in UI)
                    elif kps_203 is not None and len(kps_203) == 203:
                        keypoints = kps_203
                        kcolor = (
                            0,
                            165,
                            255,
                        )  # BGR: Orange (Indicates advanced tools triggered the 203 points)
                    else:
                        keypoints = kps_5
                        kcolor = (0, 255, 0)  # BGR: Green (Base 5 points model)

                if keypoints is not None:
                    landmarks_to_draw.append({"kps": keypoints, "color": kcolor})

        return landmarks_to_draw

    def get_compare_faces_image(
        self, img: torch.Tensor, det_faces_data: list, control: dict
    ) -> torch.Tensor:
        """
        Builds a side-by-side comparison image for all detected faces.

        For each detected face that has a matched target, creates a horizontal strip
        containing: [original_face | swapped_face | swap_mask (if available)].
        All strips are vertically stacked and returned as a single CHW tensor.
        Returns the original *img* unchanged if no matched faces are found.
        """
        _rotate_mode_params_cmp = None
        if swap_all_match_active(control):
            _rotate_mode_params_cmp = self._parameters_for_input_rotate_mode()

        imgs_to_vstack = []
        for _, fface in enumerate(det_faces_data):
            # FW-BUG-09 / FW-PERF-01/02/03: use cached match result when available
            cached_tgt = fface.get("matched_target")
            if cached_tgt is not None:
                with self.lock:
                    _default_params = dict(self.main_window.default_parameters.data)
                _face_id_2 = getattr(cached_tgt, "face_id", None)
                face_specific: dict = cast(
                    dict,
                    self.parameters.get(str(_face_id_2), {})  # type: ignore[arg-type]
                    if _face_id_2 is not None
                    else {},
                )
                parameters_for_face = ParametersDict(
                    dict(face_specific), _default_params
                )
                best_target_for_compare = cached_tgt
            else:
                if _rotate_mode_params_cmp is not None:
                    parameters_for_face = _rotate_mode_params_cmp
                    best_target_for_compare = None
                else:
                    best_target_for_compare, parameters_for_face, _ = (
                        self._find_best_target_match(fface["embedding"], control)
                    )
            if parameters_for_face:
                modified_face = self.get_cropped_face_using_kps(
                    img, fface["kps_5"], cast(dict, parameters_for_face)
                )
                # FW-PERF-03: skip enhance_core in compare view — diagnostic only,
                # enhancement is too expensive to run twice per face.
                imgs_to_cat_horizontally = []
                original_face_from_swap_core = fface.get("original_face")
                if original_face_from_swap_core is not None:
                    imgs_to_cat_horizontally.append(
                        original_face_from_swap_core.permute(2, 0, 1)
                    )
                imgs_to_cat_horizontally.append(modified_face)
                swap_mask_from_swap_core = fface.get("swap_mask")
                if swap_mask_from_swap_core is not None:
                    mask_chw = swap_mask_from_swap_core.permute(2, 0, 1)
                    if mask_chw.shape[0] == 1:
                        mask_chw = mask_chw.repeat(3, 1, 1)
                    imgs_to_cat_horizontally.append(mask_chw)
                if imgs_to_cat_horizontally:
                    min_h = min(t.shape[1] for t in imgs_to_cat_horizontally)
                    resized_imgs_to_cat = []
                    for t_img in imgs_to_cat_horizontally:
                        if t_img.shape[1] != min_h:
                            aspect_ratio = t_img.shape[2] / t_img.shape[1]
                            new_w = (
                                int(min_h * aspect_ratio)
                                if aspect_ratio > 0
                                else t_img.shape[2]
                            )
                            resized_imgs_to_cat.append(
                                self._get_cached_resize_bilinear_aa(min_h, new_w)(t_img)
                            )
                        else:
                            resized_imgs_to_cat.append(t_img)
                    imgs_to_vstack.append(torch.cat(resized_imgs_to_cat, dim=2))

        if imgs_to_vstack:
            max_width_for_vstack = max(
                img_strip.size(2) for img_strip in imgs_to_vstack
            )
            padded_strips_for_vstack = [
                torch.nn.functional.pad(
                    img_strip, (0, max_width_for_vstack - img_strip.size(2), 0, 0)
                )
                for img_strip in imgs_to_vstack
            ]
            return torch.cat(padded_strips_for_vstack, dim=1)
        return img

    def get_cropped_face_using_kps(
        self,
        img: torch.Tensor,
        kps_5: np.ndarray,
        parameters: dict,
        interp_mode: str = "bilinear",
    ) -> torch.Tensor:
        """
        Aligns and crops a 512×512 face patch from *img* using the 5-point keypoints.
        OPTIMIZED: Uses Kornia to warp directly on the GPU, avoiding CPU decomposition.

        Args:
            img:         Full-frame CHW uint8 tensor.
            kps_5:       5-point facial keypoints (numpy array, shape [5, 2]).
            parameters:  Per-face parameter dict containing at least ``SwapModelSelection``.
            interp_mode: Interpolation mode for warp_affine (e.g. "bilinear" or "bicubic").

        Returns:
            CHW uint8 tensor of shape [3, 512, 512].
        """
        tform = self.get_face_similarity_tform(parameters["SwapModelSelection"], kps_5)

        M_tensor = (
            torch.from_numpy(cast(np.ndarray, tform.params)[0:2])
            .float()
            .unsqueeze(0)
            .to(img.device)
        )

        # Cast to float32 for Kornia
        img_b = img.unsqueeze(0) if img.dim() == 3 else img
        img_b_float = img_b.float()

        face_512_aligned = kgm.warp_affine(
            img_b_float,
            M_tensor,
            dsize=(512, 512),
            mode=interp_mode,
            align_corners=True,
        ).squeeze(0)

        # Convert back to original dtype (uint8)
        return face_512_aligned.to(img.dtype)

    def get_face_similarity_tform(
        self, swapper_model: str, kps_5: np.ndarray
    ) -> trans.SimilarityTransform:
        """
        Computes the similarity transform that maps the detected 5-point keypoints
        to the canonical face template for the given *swapper_model*.

        Different swapper architectures use different alignment templates
        (ArcFace 128 crop, ArcFace map crop, or FFHQ-aligned crop for CSCS/Ghost).

        Args:
            swapper_model: The name of the active swapper (e.g. ``"Inswapper128"``).
            kps_5:         Detected 5-point keypoints, shape [5, 2].

        Returns:
            Fitted ``skimage.transform.SimilarityTransform``.

        Raises:
            ValueError: If the transform estimation fails (degenerate face geometry).
        """
        if swapper_model in self.REHIFACE_MODELS:
            # ReHiFace-S (FaceFusion hififace): mtcnn_512 landmark template at 512 px
            dst = np.squeeze(faceutil.get_mtcnn_512_template(512))
        elif swapper_model in ("CSCS", "BlendSwap-256", "UniFace-256"):
            # FFHQ 512 template (FaceFusion ``ffhq_512``) for CSCS / BlendSwap / UniFace target crop.
            dst = self.models_processor.FFHQ_kps
        elif swapper_model in self.GHOSTFACE_MODELS or swapper_model == "AlphaFace":
            dst = faceutil.get_arcface_template(image_size=512, mode="arcfacemap")
            if swapper_model == "AlphaFace":
                # AlphaFace only matches the five yaw templates. The two trailing
                # pitch templates can select a noticeably different crop scale for
                # near-profile faces, which pops between frames.
                dst = dst[:5]
                dst = dst * (112.0 / 128.0)
                dst[:, :, 0] += (512.0 / 128.0) * 8.0

            M, pose_index = faceutil.estimate_norm_arcface_template(kps_5, src=dst)
            tform = trans.SimilarityTransform()
            tform.params[0:2] = M
            return self._tag_swapper_template(tform, dst[pose_index])
        else:
            mode = (
                "inswapper128"
                if swapper_model in self.INSWAPPER_TEMPLATE_MODELS
                else "arcface128"
            )
            dst = np.squeeze(faceutil.get_arcface_template(image_size=512, mode=mode))

        tform = faceutil.estimate_face_similarity(kps_5, dst)
        if tform is None:
            raise faceutil.FaceAlignmentError(
                f"{swapper_model} transform estimation failed (degenerate face geometry)"
            )
        return self._tag_swapper_template(tform, dst)

    @staticmethod
    def _tag_swapper_template(tform, template: np.ndarray):
        """Remember the crop-space landmarks for the restorer's "Blend" alignment."""
        tform._swapper_template_dst = np.array(template, dtype=np.float32)
        return tform

    @staticmethod
    def _restorer_blend_template(
        tform, swapper_model: str, parameters: dict
    ) -> np.ndarray:
        """Landmarks of the swapped 512 crop, including the Face Scale adjustment.

        AlphaFace applies Face Scale when pasting back, so its crop is unscaled.
        """
        dst = tform._swapper_template_dst
        if swapper_model == "AlphaFace" or not parameters.get(
            "FaceAdjEnableToggle", False
        ):
            return dst
        try:
            scale = 1.0 + float(parameters.get("FaceScaleAmountSlider", 0)) / 100.0
        except (TypeError, ValueError):
            return dst
        return (dst - 256.0) * scale + 256.0

    def get_transformed_and_scaled_faces(
        self, tform, img, interp_mode: str = "bilinear", only_256: bool = False
    ):
        """
        Applies the similarity transform to extract aligned face crops at four resolutions.
        OPTIMIZED: GPU warping directly from transformation matrix using Kornia.

        Args:
            tform:       Fitted ``SimilarityTransform`` from ``get_face_similarity_tform``.
            img:         Full-frame CHW uint8 tensor.
            interp_mode: Interpolation mode for warp_affine (e.g. "bilinear" or "bicubic").
            only_256:    Skip the 384px and 128px resizes and alias those slots onto
                         the 512px/256px crops (used by AlphaFace).

        Returns:
            Tuple ``(face_512, face_384, face_256, face_128)``, all CHW uint8 tensors.
        """
        # Cast to float32 for Kornia's grid_sample compatibility on CUDA
        img_b = img.unsqueeze(0) if img.dim() == 3 else img
        img_b_float = img_b.float()

        if img_b_float.shape[0] == 1:
            original_face_512 = faceutil.warp_affine_cpu_matrix(
                img_b_float,
                cast(np.ndarray, tform.params)[0:2],
                dsize=(512, 512),
                mode=interp_mode,
                align_corners=True,
            ).squeeze(0)
        else:
            M_tensor = (
                torch.from_numpy(cast(np.ndarray, tform.params)[0:2])
                .float()
                .unsqueeze(0)
                .to(img.device)
            )
            original_face_512 = kgm.warp_affine(
                img_b_float,
                M_tensor,
                dsize=(512, 512),
                mode=interp_mode,
                align_corners=True,
            ).squeeze(0)

        # Convert back to original dtype (uint8) before passing to torchvision resizers
        original_face_512 = original_face_512.to(img.dtype)

        assert self.t256 is not None, (
            "t256 must be initialized via set_scaling_transforms"
        )
        original_face_256 = self.t256(original_face_512)
        if only_256:
            return (
                original_face_512,
                original_face_512,
                original_face_256,
                original_face_256,
            )

        assert self.t384 is not None, (
            "t384 must be initialized via set_scaling_transforms"
        )
        assert self.t128 is not None, (
            "t128 must be initialized via set_scaling_transforms"
        )
        original_face_384 = self.t384(original_face_512)
        original_face_128 = self.t128(original_face_256)
        return (
            original_face_512,
            original_face_384,
            original_face_256,
            original_face_128,
        )

    @staticmethod
    def _apply_likeness(
        source_latent: torch.Tensor, target_latent: torch.Tensor, params: dict
    ) -> torch.Tensor:
        """FW-QUAL-09: Identity Boost (Face Likeness) via SLERP / LERP on ArcFace embeddings.

        Promoted from inner function to @staticmethod so it is reusable and not
        re-created on every call to get_affined_face_dim_and_swapping_latents.
        """
        if not params.get("FaceLikenessEnableToggle", False):
            return source_latent

        factor = float(params.get("FaceLikenessFactorDecimalSlider", 0.0))
        if factor == 0.0:
            return source_latent

        # 1. Capture original energy (Norms are generally constant in ArcFace)
        s_norm = torch.norm(source_latent)
        t_norm = torch.norm(target_latent)

        if s_norm < 1e-6 or t_norm < 1e-6:
            return source_latent

        # 2. Normalize to get directional vectors on the hypersphere
        s_dir = source_latent / s_norm
        t_dir = target_latent / t_norm

        if factor < 0.0:
            # --- INTERPOLATION (SLERP) ---
            # Move naturally towards the target face along the sphere
            t = 1.0 + factor

            cos_theta = torch.sum(s_dir * t_dir)
            cos_theta = torch.clamp(cos_theta, -0.9999, 0.9999)
            theta = torch.acos(cos_theta)
            sin_theta = torch.sin(theta)

            if sin_theta < 1e-3:
                blended_dir = (1.0 - t) * t_dir + t * s_dir
            else:
                weight_t = torch.sin((1.0 - t) * theta) / sin_theta
                weight_s = torch.sin(t * theta) / sin_theta
                blended_dir = weight_t * t_dir + weight_s * s_dir
        else:
            # --- EXTRAPOLATION (LERP) ---
            # Push the vector away from the target to exaggerate the source identity
            difference_vector = s_dir - t_dir
            blended_dir = s_dir + (factor * difference_vector)

        # 3. Always restore original Source Energy to prevent latent space corruption
        blended_dir = blended_dir / torch.norm(blended_dir)
        final_latent = blended_dir * s_norm

        return final_latent

    def _store_raw_source_latent_in_cache(
        self,
        latent_s: torch.Tensor,
        out_cache: dict | None,
        s_e: np.ndarray | None,
        swapper_model: str,
    ) -> None:
        """Store source-side latent under id(s_e) and under hash(s_e) for buffer dedup."""
        if out_cache is None or s_e is None:
            return
        t = latent_s.clone()
        _m = str(swapper_model)
        kid = (id(s_e), _m)
        out_cache[kid] = t
        try:
            out_cache[("h", hash(s_e.tobytes()), _m)] = t
        except Exception:
            pass

    def get_affined_face_dim_and_swapping_latents(
        self,
        original_faces: tuple,
        swapper_model,
        dfm_model_name,
        s_e,
        t_e,
        parameters,
        cmddebug,
        tform,
        *,
        cached_source_latent_torch: torch.Tensor | None = None,
        source_latent_out_cache: dict | None = None,
        blendswap_source_rgb112: torch.Tensor | None = None,
        uniface_source_rgb256: torch.Tensor | None = None,
        swapper_autores_track_id: int = -1,
    ):
        """
        Selects the correct input face resolution and computes the swapping latent vector
        for the active swapper model.

        Args:
            original_faces: Tuple ``(face_512, face_384, face_256, face_128)`` of CHW tensors.
            swapper_model:  Active swapper name (e.g. ``"Inswapper128"``).
            dfm_model_name: DFM model filename; used only when swapper_model is ``"DeepFaceLive (DFM)"``.
            s_e:            Source ArcFace embedding (numpy array) or ``None`` for DFM.
            t_e:            Target ArcFace embedding (numpy array) or ``None``.
            parameters:     Per-face parameter dict.
            cmddebug:       Whether command-line debug output is enabled.
            tform:          Similarity transform (used by Inswapper auto-resolution).
            cached_source_latent_torch: Precomputed source-side latent tensor (before Face Likeness).
            source_latent_out_cache: Optional dict; stores S-latent under id(s_e) and hash(s_e).

        Returns:
            Tuple ``(input_face_affined, dfm_model_instance, dim, latent)`` where
            *input_face_affined* is ``None`` on failure, *dim* is the resolution multiplier
            (1=128, 2=256, 3=384, 4=512), and *latent* is the model-specific embedding tensor.
        """
        original_face_512, original_face_384, original_face_256, original_face_128 = (
            original_faces
        )

        dfm_model_instance = None
        input_face_affined = None
        dim = 1
        latent = None

        # FW-QUAL-09: apply_likeness_with_norm_preservation promoted to @staticmethod.
        # Use self._apply_likeness(...) everywhere below.

        # --- Inswapper128 Logic ---
        if swapper_model == "Inswapper128":
            # FS-ROBUST-01: calc_inswapper_latent may return None on emap failure
            _device = self.models_processor.get_effective_torch_device()
            if cached_source_latent_torch is not None:
                latent_s = cached_source_latent_torch.to(_device)
            else:
                _s_latent_np = self.models_processor.calc_inswapper_latent(s_e)
                if _s_latent_np is None:
                    print(
                        "[ERROR] calc_inswapper_latent returned None "
                        "(missing source embedding or emap unavailable). Skipping swap."
                    )
                    return input_face_affined, dfm_model_instance, dim, latent
                latent_s = torch.from_numpy(_s_latent_np).float().to(_device)
                self._store_raw_source_latent_in_cache(
                    latent_s, source_latent_out_cache, s_e, swapper_model
                )
            _t_latent_np = self.models_processor.calc_inswapper_latent(t_e)
            if _t_latent_np is None:
                print(
                    "[ERROR] calc_inswapper_latent returned None "
                    "(missing target embedding or emap unavailable). Skipping swap."
                )
                return input_face_affined, dfm_model_instance, dim, latent
            dst_latent = torch.from_numpy(_t_latent_np).float().to(_device)

            latent = self._apply_likeness(latent_s, dst_latent, parameters)

            dim = 1
            if self._swapper_res_auto_enabled(parameters):
                sc = float(tform.scale)
                if sc <= 1.00:
                    raw_dim = 4
                elif sc <= 1.75:
                    raw_dim = 3
                elif sc <= 2:
                    raw_dim = 2
                else:
                    raw_dim = 1
                dim = raw_dim
                control = self.local_control_state_from_feeder
                tid = int(swapper_autores_track_id)
                # A paused preview has no previous frame to stay consistent with.
                if (
                    control.get(
                        "PerformanceSwapperAutoresHysteresisEnableToggle", False
                    )
                    and tid >= 0
                    and not self.is_single_frame
                ):
                    dim_by_track = self.video_processor.swapper_autores_dim_by_track
                    ema = float(
                        control.get(
                            "PerformanceSwapperAutoresMotionEmaDecimalSlider", 0.35
                        )
                    )
                    ema = max(0.05, min(0.95, ema))
                    # Lower EMA → smoother motion proxy → wider deadband; higher EMA → tighter.
                    _hy = 0.05 + (0.95 - ema) * (0.20 - 0.05) / 0.90
                    prev_d = dim_by_track.get(tid)
                    if prev_d is not None and raw_dim < prev_d:
                        thr = {4: 1.0, 3: 1.75, 2: 2.0}.get(prev_d, 0.0)
                        if sc <= thr + _hy:
                            dim = prev_d
                    dim_by_track[tid] = dim
                if dim == 4:
                    input_face_affined = original_face_512
                elif dim == 3:
                    input_face_affined = original_face_384
                elif dim == 2:
                    input_face_affined = original_face_256
                else:
                    input_face_affined = original_face_128
            else:
                if parameters["SwapperResSelection"] == "128":
                    dim = 1
                    input_face_affined = original_face_128
                elif parameters["SwapperResSelection"] == "256":
                    dim = 2
                    input_face_affined = original_face_256
                elif parameters["SwapperResSelection"] == "384":
                    dim = 3
                    input_face_affined = original_face_384
                elif parameters["SwapperResSelection"] == "512":
                    dim = 4
                    input_face_affined = original_face_512

            self._note_pipeline_profile_inswapper_dim(dim, parameters)

        # --- AlphaFace Logic ---
        elif swapper_model == "AlphaFace":
            _device = self.models_processor.get_effective_torch_device()
            _s_latent_np = self.models_processor.calc_swapper_latent_alphaface(s_e)
            if _s_latent_np is None:
                print(
                    "[ERROR] calc_swapper_latent_alphaface returned None. Skipping swap."
                )
                return input_face_affined, dfm_model_instance, dim, latent

            latent = torch.from_numpy(_s_latent_np).float().to(_device)
            self._store_raw_source_latent_in_cache(
                latent, source_latent_out_cache, s_e, swapper_model
            )

            if parameters.get("FaceLikenessEnableToggle", False):
                _t_latent_np = self.models_processor.calc_swapper_latent_alphaface(t_e)
                if _t_latent_np is None:
                    print(
                        "[ERROR] calc_swapper_latent_alphaface returned None for the "
                        "target face. Skipping swap."
                    )
                    return input_face_affined, dfm_model_instance, dim, None
                dst_latent = torch.from_numpy(_t_latent_np).float().to(_device)
                latent = self._apply_likeness(latent, dst_latent, parameters)

            alpha_res = str(parameters.get("AlphaFaceResSelection", "256"))
            if alpha_res == "Auto":
                if tform.scale <= 1.10:
                    dim = 4
                    input_face_affined = original_face_512
                else:
                    dim = 2
                    input_face_affined = original_face_256
            elif alpha_res == "512":
                dim = 4
                input_face_affined = original_face_512
            else:
                dim = 2
                input_face_affined = original_face_256

        # --- InStyleSwapper Logic ---
        elif swapper_model in (
            "InStyleSwapper256 Version A",
            "InStyleSwapper256 Version B",
            "InStyleSwapper256 Version C",
        ):
            version = swapper_model[-1]
            _device = self.models_processor.get_effective_torch_device()
            if cached_source_latent_torch is not None:
                latent_s = cached_source_latent_torch.to(_device)
            else:
                _s_iss = self.models_processor.calc_swapper_latent_iss(s_e, version)
                if _s_iss is None:
                    print(
                        "[ERROR] calc_swapper_latent_iss returned None "
                        "(missing source embedding or emap). Skipping swap."
                    )
                    return input_face_affined, dfm_model_instance, dim, latent
                latent_s = torch.from_numpy(_s_iss).float().to(_device)
                self._store_raw_source_latent_in_cache(
                    latent_s, source_latent_out_cache, s_e, swapper_model
                )
            _t_iss = self.models_processor.calc_swapper_latent_iss(t_e, version)
            if _t_iss is None:
                print(
                    "[ERROR] calc_swapper_latent_iss returned None "
                    "(missing target embedding or emap). Skipping swap."
                )
                return input_face_affined, dfm_model_instance, dim, latent
            dst_latent = torch.from_numpy(_t_iss).float().to(_device)

            latent = self._apply_likeness(latent_s, dst_latent, parameters)

            if (
                (
                    parameters["SwapModelSelection"] == "InStyleSwapper256 Version A"
                    and parameters["InStyleResAEnableToggle"]
                )
                or (
                    parameters["SwapModelSelection"] == "InStyleSwapper256 Version B"
                    and parameters["InStyleResBEnableToggle"]
                )
                or (
                    parameters["SwapModelSelection"] == "InStyleSwapper256 Version C"
                    and parameters["InStyleResCEnableToggle"]
                )
            ):
                dim = 4
                input_face_affined = original_face_512
            else:
                dim = 2
                input_face_affined = original_face_256

        # --- SimSwap Logic ---
        elif swapper_model in ("SimSwap512", "SimSwap512-CrossFace"):
            _device = self.models_processor.get_effective_torch_device()
            if cached_source_latent_torch is not None:
                latent_s = cached_source_latent_torch.to(_device)
            else:
                if swapper_model == "SimSwap512-CrossFace":
                    _src_np = self.models_processor.calc_crossface_simswap_latent(s_e)
                    if _src_np is None:
                        print(
                            "[ERROR] SimSwap512-CrossFace latent prep failed (source). Skipping swap."
                        )
                        return input_face_affined, dfm_model_instance, dim, latent
                else:
                    _src_np = self.models_processor.calc_swapper_latent_simswap512(s_e)
                latent_s = torch.from_numpy(_src_np).float().to(_device)
                self._store_raw_source_latent_in_cache(
                    latent_s, source_latent_out_cache, s_e, swapper_model
                )
            if swapper_model == "SimSwap512-CrossFace":
                _dst_np = self.models_processor.calc_crossface_simswap_latent(t_e)
                if _dst_np is None:
                    print(
                        "[ERROR] SimSwap512-CrossFace latent prep failed (target). Skipping swap."
                    )
                    return input_face_affined, dfm_model_instance, dim, latent
            else:
                _dst_np = self.models_processor.calc_swapper_latent_simswap512(t_e)
            dst_latent = torch.from_numpy(_dst_np).float().to(_device)

            latent = self._apply_likeness(latent_s, dst_latent, parameters)

            dim = 4
            input_face_affined = original_face_512

        # --- GhostFace Logic ---
        # FW-QUAL-10: use GHOSTFACE_MODELS frozenset
        elif swapper_model in self.GHOSTFACE_MODELS:
            _device = self.models_processor.get_effective_torch_device()
            if cached_source_latent_torch is not None:
                latent_s = cached_source_latent_torch.to(_device)
            else:
                latent_s = (
                    torch.from_numpy(
                        self.models_processor.calc_swapper_latent_ghost(s_e)
                    )
                    .float()
                    .to(_device)
                )
                self._store_raw_source_latent_in_cache(
                    latent_s, source_latent_out_cache, s_e, swapper_model
                )
            dst_latent = (
                torch.from_numpy(self.models_processor.calc_swapper_latent_ghost(t_e))
                .float()
                .to(_device)
            )

            latent = self._apply_likeness(latent_s, dst_latent, parameters)

            dim = 2
            input_face_affined = original_face_256

        # --- HyperSwap (FaceFusion 3.3, 256 px, arcface_128 crop + L2-normalized w600k embedding) ---
        elif swapper_model in self.HYPERSWAP_MODELS:
            _device = self.models_processor.get_effective_torch_device()
            if cached_source_latent_torch is not None:
                latent_s = cached_source_latent_torch.to(_device)
            else:
                _s_lat = self.models_processor.calc_hyperswap_latent(s_e)
                if _s_lat is None:
                    print(
                        "[ERROR] calc_hyperswap_latent returned None (invalid embedding). Skipping swap."
                    )
                    return input_face_affined, dfm_model_instance, dim, latent
                latent_s = torch.from_numpy(_s_lat).float().to(_device)
                self._store_raw_source_latent_in_cache(
                    latent_s, source_latent_out_cache, s_e, swapper_model
                )
            _t_lat = self.models_processor.calc_hyperswap_latent(t_e)
            if _t_lat is None:
                print(
                    "[ERROR] calc_hyperswap_latent returned None (invalid embedding). Skipping swap."
                )
                return input_face_affined, dfm_model_instance, dim, latent
            dst_latent = torch.from_numpy(_t_lat).float().to(_device)

            latent = self._apply_likeness(latent_s, dst_latent, parameters)

            dim = 2
            input_face_affined = original_face_256

        # --- ReHiFace-S (FaceFusion hififace_unofficial_256 + crossface_hififace, mtcnn_512 crop) ---
        elif swapper_model in self.REHIFACE_MODELS:
            _device = self.models_processor.get_effective_torch_device()
            if cached_source_latent_torch is not None:
                latent_s = cached_source_latent_torch.to(_device)
            else:
                _s_lat = self.models_processor.calc_rehiface_source_latent(s_e)
                if _s_lat is None:
                    print(
                        "[ERROR] ReHiFace-S latent prep returned None (invalid embedding). Skipping swap."
                    )
                    return input_face_affined, dfm_model_instance, dim, latent
                latent_s = torch.from_numpy(_s_lat).float().to(_device)
                self._store_raw_source_latent_in_cache(
                    latent_s, source_latent_out_cache, s_e, swapper_model
                )
            _t_lat = self.models_processor.calc_hyperswap_latent(t_e)
            if _t_lat is None:
                print(
                    "[ERROR] ReHiFace-S latent prep returned None (invalid embedding). Skipping swap."
                )
                return input_face_affined, dfm_model_instance, dim, latent
            dst_latent = torch.from_numpy(_t_lat).float().to(_device)

            latent = self._apply_likeness(latent_s, dst_latent, parameters)

            dim = 2
            input_face_affined = original_face_256

        # --- CSCS Logic ---
        elif swapper_model == "CSCS":
            _device = self.models_processor.get_effective_torch_device()
            if cached_source_latent_torch is not None:
                latent_s = cached_source_latent_torch.to(_device)
            else:
                latent_s = (
                    torch.from_numpy(
                        self.models_processor.calc_swapper_latent_cscs(s_e)
                    )
                    .float()
                    .to(_device)
                )
                self._store_raw_source_latent_in_cache(
                    latent_s, source_latent_out_cache, s_e, swapper_model
                )
            dst_latent = (
                torch.from_numpy(self.models_processor.calc_swapper_latent_cscs(t_e))
                .float()
                .to(_device)
            )

            latent = self._apply_likeness(latent_s, dst_latent, parameters)

            dim = 2
            input_face_affined = original_face_256

        # --- BlendSwap-256 (FaceFusion blendswap_256: ArcFace-112 source image + FFHQ target) ---
        elif swapper_model in self.BLENDSWAP_MODELS:
            _device = self.models_processor.get_effective_torch_device()
            if cached_source_latent_torch is not None:
                latent_s = cached_source_latent_torch.to(_device)
            else:
                if blendswap_source_rgb112 is None:
                    print(
                        "[ERROR] BlendSwap-256 requires a source face image with kps_5 "
                        "(assign an input face card). Skipping swap."
                    )
                    return input_face_affined, dfm_model_instance, dim, latent
                _bs = blendswap_source_rgb112
                if _bs.dim() == 3:
                    _bs = _bs.unsqueeze(0)
                latent_s = _bs.float().to(_device).contiguous()
                self._store_raw_source_latent_in_cache(
                    latent_s, source_latent_out_cache, s_e, swapper_model
                )
            latent = latent_s
            dim = 2
            input_face_affined = original_face_256

        # --- UniFace-256 (FaceFusion: FFHQ 256² source RGB [0,1] + normalized target) ---
        elif swapper_model in self.UNIFACE_MODELS:
            _device = self.models_processor.get_effective_torch_device()
            if cached_source_latent_torch is not None:
                latent_s = cached_source_latent_torch.to(_device)
            else:
                if uniface_source_rgb256 is None:
                    print(
                        "[ERROR] UniFace-256 requires a source face image with kps_5 "
                        "(assign an input face card). Skipping swap."
                    )
                    return input_face_affined, dfm_model_instance, dim, latent
                _uf = uniface_source_rgb256
                if _uf.dim() == 3:
                    _uf = _uf.unsqueeze(0)
                latent_s = _uf.float().to(_device).contiguous()
                self._store_raw_source_latent_in_cache(
                    latent_s, source_latent_out_cache, s_e, swapper_model
                )
            latent = latent_s
            dim = 2
            input_face_affined = original_face_256

        # --- DFM Logic ---
        elif swapper_model == "DeepFaceLive (DFM)" and dfm_model_name:
            # Explicitly notify FaceSwappers to unload the previous ONNX model
            # This prevents VRAM leaks when switching to heavy DFM models.
            self.models_processor.face_swappers._manage_model("DeepFaceLive (DFM)")
            self.models_processor.face_swappers.current_swapper_model = (
                "DeepFaceLive (DFM)"
            )

            dfm_model_instance = self.models_processor.load_dfm_model(dfm_model_name)

            # FIX: Attach the filename to the instance so we can robustly extract its resolution later
            if dfm_model_instance is not None:
                dfm_model_instance._dfm_filename_fallback = dfm_model_name

            latent = []
            input_face_affined = original_face_512
            dim = 4

        return input_face_affined, dfm_model_instance, dim, latent

    def _fix_drift_and_texture(
        self,
        current_face: torch.Tensor,
        prev_face: torch.Tensor,
        first_face: torch.Tensor,
        blend_texture: bool = True,
    ) -> torch.Tensor:
        """
        Corrects spatial drift via Phase Correlation and restores skin textures
        (high frequency) to prevent the plastic effect from multiple iterations.
        Includes an improved LAB-space Adaptive Instance Normalization (AdaIN)
        to lock color and contrast without destroying white balance.
        Expected tensors in [C, H, W] format as Floats (0.0 - 1.0).
        """
        device = current_face.device

        # --- 1. ANTI-DRIFT (Phase Correlation FFT) ---
        anchor_face = first_face if first_face is not None else prev_face

        gray_curr = current_face.mean(dim=0, keepdim=True)
        gray_anchor = anchor_face.mean(dim=0, keepdim=True)

        H, W = gray_curr.shape[1], gray_curr.shape[2]

        gray_curr_blurred = self._DRIFT_TEXTURE_BLUR(gray_curr)
        gray_anchor_blurred = self._DRIFT_TEXTURE_BLUR(gray_anchor)

        window_y = torch.hann_window(H, device=device).view(H, 1)
        window_x = torch.hann_window(W, device=device).view(1, W)
        window = window_y * window_x

        G_curr = torch.fft.fft2(gray_curr_blurred * window)
        G_anchor = torch.fft.fft2(gray_anchor_blurred * window)

        R = G_anchor * torch.conj(G_curr)
        R = R / (torch.abs(R) + 1e-8)

        r = torch.fft.ifft2(R).real
        r = torch.fft.fftshift(r)

        max_idx = r.argmax()
        dy = (max_idx // W).item() - H // 2
        dx = (max_idx % W).item() - W // 2

        max_drift = max(2, int(H * 0.015))

        if abs(dy) <= 1 and abs(dx) <= 1:
            dy, dx = 0, 0
        elif abs(dy) > max_drift or abs(dx) > max_drift:
            dy, dx = 0, 0

        if dy != 0 or dx != 0:
            current_face = torch.roll(current_face, shifts=(dy, dx), dims=(1, 2))

            if dy > 0:
                current_face[:, :dy, :] = anchor_face[:, :dy, :]
            elif dy < 0:
                current_face[:, dy:, :] = anchor_face[:, dy:, :]
            if dx > 0:
                current_face[:, :, :dx] = anchor_face[:, :, :dx]
            elif dx < 0:
                current_face[:, :, dx:] = anchor_face[:, :, dx:]

        # --- 2. TEXTURE & COLOR PRESERVATION ---
        if blend_texture and first_face is not None:
            # --- Improved Color & Luminance Lock (LAB AdaIN) ---
            # Operating in LAB color space prevents the destruction of white balance
            # and contrast that happens when normalizing RGB channels independently.

            # Convert to LAB (requires [B, C, H, W] shape)
            curr_bchw = current_face.unsqueeze(0).clamp(0.0, 1.0)
            first_bchw = first_face.unsqueeze(0).clamp(0.0, 1.0)

            curr_lab = kc.rgb_to_lab(curr_bchw)
            first_lab = kc.rgb_to_lab(first_bchw)

            # Calculate Mean and Std for each LAB channel independently
            mean_curr = curr_lab.mean(dim=(2, 3), keepdim=True)
            std_curr = curr_lab.std(dim=(2, 3), keepdim=True) + 1e-6

            mean_first = first_lab.mean(dim=(2, 3), keepdim=True)
            std_first = first_lab.std(dim=(2, 3), keepdim=True) + 1e-6

            # Apply Adaptive Instance Normalization
            matched_lab = (curr_lab - mean_curr) * (std_first / std_curr) + mean_first

            # Convert back to RGB and remove batch dimension
            current_face = kc.lab_to_rgb(matched_lab).squeeze(0).clamp(0.0, 1.0)

            # --- Frequency Separation (Micro-details) ---
            k = max(3, (H // 32) * 2 + 1)
            blur_tex = self._get_cached_gaussian_blur(k, k * 0.3)

            low_pass_first = blur_tex(first_face)
            high_pass_first = first_face - low_pass_first

            # Dampen the high frequencies slightly to avoid over-sharpening noise
            high_pass_first = torch.clamp(high_pass_first, -0.3, 0.3) * 0.75

            low_pass_curr = blur_tex(current_face)

            # Reconstruct the image: New structural shape (low freq) + Original skin texture (high freq)
            current_face = low_pass_curr + high_pass_first

        return torch.clamp(current_face, 0.0, 1.0)

    def _hyperswap_native_mask_strength(self, swapper_model, parameters) -> float:
        """Blend strength (0..1) for HyperSwap's own mask output; 0 when off/unavailable."""
        if swapper_model not in self.HYPERSWAP_MODELS:
            return 0.0
        if not parameters.get("HyperSwapNativeMaskEnableToggle", False):
            return 0.0
        if not self.models_processor.hyperswap_native_mask_ready():
            return 0.0
        try:
            strength = float(parameters.get("HyperSwapNativeMaskStrengthSlider", 100))
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, strength / 100.0))

    def _apply_hyperswap_native_mask(
        self,
        swap_mask: torch.Tensor,
        native_mask: torch.Tensor,
        strength: float,
    ) -> torch.Tensor:
        """Attenuate ``swap_mask`` with the region HyperSwap considers valid.

        The raw output is not guaranteed to peak at exactly 1.0, so it is renormalized;
        a peak that stays low means a degenerate prediction and is ignored.
        """
        mask = native_mask.detach().float()
        while mask.dim() > 3:
            mask = mask[0]
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        peak = float(mask.amax())
        if peak < 0.5:
            return swap_mask
        mask = (mask / peak).clamp_(0.0, 1.0)
        if mask.shape[-2:] != swap_mask.shape[-2:]:
            mask = self._get_cached_resize_bilinear_aa(
                int(swap_mask.shape[-2]), int(swap_mask.shape[-1])
            )(mask)
        if strength < 1.0:
            mask = 1.0 - strength * (1.0 - mask)
        return swap_mask * mask.to(swap_mask.dtype)

    def get_swapped_and_prev_face(
        self,
        output,
        input_face_affined,
        original_face_512,
        latent,
        itex,
        dim,
        swapper_model,
        dfm_model,
        parameters,
        native_mask_out=None,
    ):
        """
        Runs the swapper model inference and returns the swapped face tensor.

        Applies optional pre-swap sharpness, executes the swapper loop *itex* times
        (strength slider), and delegates to the architecture-specific branch
        (Inswapper, Ghost, SimSwap, InStyle, CSCS, or DFM).

        Args:
            output:             Pre-allocated output tensor (HWC float32, [0..1]).
            input_face_affined: Aligned face CHW tensor at the chosen resolution.
            original_face_512:  Unmodified 512-px face CHW uint8 tensor (used by DFM).
            latent:             Swapping latent computed by ``get_affined_face_dim_and_swapping_latents``.
            itex:               Number of inference iterations (from StrengthAmountSlider).
            dim:                Resolution multiplier (1=128, 2=256, 3=384, 4=512).
            swapper_model:      Active swapper name.
            dfm_model:          Loaded ``DFMModel`` instance, or ``None`` for non-DFM swappers.
            parameters:         Per-face parameter dict.
            native_mask_out:    Optional pre-allocated ``(1, 1, 256, 256)`` tensor filled with
                                HyperSwap's own mask output when it is available.

        Returns:
            Tuple ``(swap_chw_uint8, prev_face_hwc_float)``.
        """
        if parameters["PreSwapSharpnessDecimalSlider"] != 1.0:
            input_face_affined = input_face_affined.permute(2, 0, 1)
            input_face_affined = v2.functional.adjust_sharpness(
                input_face_affined, parameters["PreSwapSharpnessDecimalSlider"]
            )
            input_face_affined = input_face_affined.permute(1, 2, 0)

        # prev_face is updated at the start of each iteration so that after
        # N iterations it holds the N-1 result.  The alpha blend in swap_core
        # then interpolates between pass N-1 and pass N for fractional slider values.
        # Initialized here as a fallback for the DFM branch and itex=0 edge case.
        prev_face = input_face_affined.clone()
        first_pass_face = None

        # Strength mode 2 toggle
        use_mode_2 = parameters.get("StrengthMode2EnableToggle", False)

        if swapper_model == "Inswapper128":
            # Custom: torch batched forward for dim>1. ORT/TRT: optional single batched
            # IOBinding (VISIOMASTER_INSWAPPER_ORT_BATCH=1) or per-tile fallback.
            for k in range(itex):
                prev_face = (
                    input_face_affined.clone()
                )  # save N-1 result before this pass

                tile_coords: list[tuple[int, int]] = []
                tiles_list: list[torch.Tensor] = []
                for j in range(dim):
                    for i in range(dim):
                        tiles_list.append(
                            input_face_affined[j::dim, i::dim]
                            .permute(2, 0, 1)
                            .contiguous()
                        )
                        tile_coords.append((j, i))
                n_tiles = len(tiles_list)
                batch_input = (
                    torch.stack(tiles_list, dim=0)
                    if n_tiles > 1
                    else tiles_list[0].unsqueeze(0)
                )
                batch_output = torch.empty_like(batch_input)

                used_batch_merge = False
                if self.models_processor.provider_name == "Custom" and dim > 1:
                    self.models_processor.run_inswapper_batched(
                        batch_input, latent, batch_output
                    )
                    used_batch_merge = True
                elif dim > 1 and self.models_processor.provider_name != "Custom":
                    used_batch_merge = self.models_processor.run_inswapper_ort_batched(
                        batch_input, latent, batch_output
                    )

                if used_batch_merge:
                    tile_sums = batch_output.abs().sum(dim=(1, 2, 3))
                    zero_mask = tile_sums < 1.0
                    if zero_mask.any():
                        batch_output[zero_mask] = batch_input[zero_mask]

                    if use_mode_2:
                        temp_output = input_face_affined.clone()
                        for idx, (j, i) in enumerate(tile_coords):
                            temp_output[j::dim, i::dim] = batch_output[idx].permute(
                                1, 2, 0
                            )

                        curr_chw = temp_output.permute(2, 0, 1)
                        if k == 0:
                            first_pass_face = curr_chw.clone()
                        else:
                            prev_chw = prev_face.permute(2, 0, 1)
                            curr_chw = self._fix_drift_and_texture(
                                curr_chw, prev_chw, first_pass_face
                            )
                            temp_output = curr_chw.permute(1, 2, 0)

                        prev_face = input_face_affined.clone()
                        input_face_affined = temp_output.clone()
                        output = torch.clamp(temp_output * 255.0, 0, 255)
                    else:
                        for idx, (j, i) in enumerate(tile_coords):
                            output[j::dim, i::dim] = batch_output[idx].permute(1, 2, 0)

                        prev_face = input_face_affined.clone()
                        input_face_affined = output.clone()
                        output = torch.mul(output, 255)
                        output = torch.clamp(output, 0, 255)
                else:
                    tile_inputs = []
                    tile_outputs = []
                    for idx in range(n_tiles):
                        t_in = tiles_list[idx].unsqueeze(0)
                        t_out = torch.empty_like(t_in)
                        tile_inputs.append(t_in)
                        tile_outputs.append(t_out)

                    with torch.no_grad():
                        for idx in range(n_tiles):
                            self.models_processor.run_inswapper(
                                tile_inputs[idx], latent, tile_outputs[idx]
                            )

                    if (
                        self.models_processor.device == "cuda"
                        and self.models_processor.provider_name != "Custom"
                    ):
                        cuda_sync.blocking_stream_sync()

                    if use_mode_2:
                        temp_output = input_face_affined.clone()
                        for idx, (j, i) in enumerate(tile_coords):
                            res = (
                                tile_inputs[idx]
                                if tile_outputs[idx].sum() < 1.0
                                else tile_outputs[idx]
                            )
                            temp_output[j::dim, i::dim] = res.squeeze(0).permute(
                                1, 2, 0
                            )

                        curr_chw = temp_output.permute(2, 0, 1)
                        if k == 0:
                            first_pass_face = curr_chw.clone()
                        else:
                            prev_chw = prev_face.permute(2, 0, 1)
                            curr_chw = self._fix_drift_and_texture(
                                curr_chw, prev_chw, first_pass_face
                            )
                            temp_output = curr_chw.permute(1, 2, 0)

                        prev_face = input_face_affined.clone()
                        input_face_affined = temp_output.clone()
                        output = torch.clamp(temp_output * 255.0, 0, 255)
                    else:
                        for idx, (j, i) in enumerate(tile_coords):
                            if tile_outputs[idx].sum() < 1.0:
                                res = tile_inputs[idx]
                            else:
                                res = tile_outputs[idx]

                            res_hwc = res.squeeze(0).permute(1, 2, 0)
                            output[j::dim, i::dim] = res_hwc

                        prev_face = input_face_affined.clone()
                        input_face_affined = output.clone()
                        output = torch.mul(output, 255)
                        output = torch.clamp(output, 0, 255)

        elif swapper_model in (
            "InStyleSwapper256 Version A",
            "InStyleSwapper256 Version B",
            "InStyleSwapper256 Version C",
        ):
            version = swapper_model[-1]
            dim_res = dim // 2

            for k in range(
                itex
            ):  # FW-QUAL-06: renamed k -> _ - Fix : Restored k to prevent crash
                prev_face = (
                    input_face_affined.clone()
                )  # save N-1 result before this pass
                tile_inputs = []
                tile_outputs = []
                tile_coords = []

                for j in range(dim_res):
                    for i in range(dim_res):
                        tile = input_face_affined[j::dim_res, i::dim_res]
                        t_in = tile.permute(2, 0, 1).contiguous().unsqueeze(0)
                        t_out = torch.empty_like(t_in)

                        tile_inputs.append(t_in)
                        tile_outputs.append(t_out)
                        tile_coords.append((j, i))

                with torch.no_grad():
                    for idx in range(len(tile_inputs)):
                        self.models_processor.run_iss_swapper(
                            tile_inputs[idx], latent, tile_outputs[idx], version
                        )

                # ORT/TRT Run() completes each tile before return; first .sum()/.max()
                # below already serializes the stream — avoid an extra global barrier.

                # --- MODE 2 ---
                if use_mode_2:
                    temp_output = input_face_affined.clone()
                    for idx, (j, i) in enumerate(tile_coords):
                        res = (
                            tile_inputs[idx]
                            if tile_outputs[idx].sum() < 1.0
                            else tile_outputs[idx]
                        )
                        temp_output[j::dim_res, i::dim_res] = res.squeeze(0).permute(
                            1, 2, 0
                        )

                    curr_chw = temp_output.permute(2, 0, 1)
                    if k == 0:
                        first_pass_face = curr_chw.clone()
                    else:
                        prev_chw = prev_face.permute(2, 0, 1)
                        curr_chw = self._fix_drift_and_texture(
                            curr_chw, prev_chw, first_pass_face
                        )
                        temp_output = curr_chw.permute(1, 2, 0)

                    prev_face = input_face_affined.clone()
                    input_face_affined = temp_output.clone()
                    output = torch.clamp(temp_output * 255.0, 0, 255)

                # --- NORMAL MODE ---
                else:
                    for idx, (j, i) in enumerate(tile_coords):
                        if tile_outputs[idx].sum() < 1.0:
                            res = tile_inputs[idx]
                        else:
                            res = tile_outputs[idx]

                        res_hwc = res.squeeze(0).permute(1, 2, 0)
                        output[j::dim_res, i::dim_res] = res_hwc

                    prev_face = input_face_affined.clone()
                    input_face_affined = output.clone()
                    output = torch.mul(output, 255)
                    output = torch.clamp(output, 0, 255)

        elif swapper_model in ("SimSwap512", "SimSwap512-CrossFace"):
            for k in range(
                itex
            ):  # FW-QUAL-06: renamed k -> _ - Fix : restored k to prevent crash
                prev_face = (
                    input_face_affined.clone()
                )  # save N-1 result before this pass
                input_face_disc = input_face_affined.permute(2, 0, 1)
                input_face_disc = torch.unsqueeze(input_face_disc, 0).contiguous()
                swapper_output = torch.empty(
                    (1, 3, 512, 512),
                    dtype=torch.float32,
                    device=self.models_processor.get_effective_torch_device(),
                ).contiguous()

                self.models_processor.run_swapper_simswap512(
                    input_face_disc, latent, swapper_output
                )

                # FW-BUG-08: use abs().max() instead of sum() for zero-face heuristic
                if swapper_output.abs().max() < 1e-4:
                    swapper_output = input_face_disc

                swapper_output = torch.squeeze(swapper_output)

                # --- MODE 2 ---
                if use_mode_2:
                    if k == 0:
                        first_pass_face = swapper_output.clone()
                    else:
                        prev_chw = prev_face.permute(2, 0, 1)
                        swapper_output = self._fix_drift_and_texture(
                            swapper_output, prev_chw, first_pass_face
                        )

                    swapper_output = swapper_output.permute(1, 2, 0)
                    prev_face = input_face_affined.clone()
                    input_face_affined = swapper_output.clone()
                    output = torch.clamp(swapper_output * 255.0, 0, 255)

                # --- NORMAL MODE ---
                else:
                    swapper_output = swapper_output.permute(1, 2, 0)
                    prev_face = input_face_affined.clone()
                    input_face_affined = swapper_output.clone()

                    output = swapper_output.clone()
                    output = torch.mul(output, 255)
                    output = torch.clamp(output, 0, 255)

        elif swapper_model == "AlphaFace":
            _use_batched_512 = dim > 2

            for k in range(itex):
                prev_face = input_face_affined

                if _use_batched_512:
                    dim_res = dim // 2
                    h_tgt = 256
                    w_tgt = 256

                    batch_input = (
                        input_face_affined.view(h_tgt, dim_res, w_tgt, dim_res, 3)
                        .permute(1, 3, 4, 0, 2)
                        .reshape(dim_res * dim_res, 3, h_tgt, w_tgt)
                        .contiguous()
                    )

                    batch_output = torch.empty_like(batch_input)
                    self.models_processor.run_swapper_alphaface_batched(
                        batch_input, latent, batch_output
                    )

                    tile_sums = batch_output.abs().sum(dim=(1, 2, 3), keepdim=True)
                    zero_mask = tile_sums < 1e-4
                    batch_output = torch.where(zero_mask, batch_input, batch_output)

                    temp_output = (
                        batch_output.view(dim_res, dim_res, 3, h_tgt, w_tgt)
                        .permute(3, 0, 4, 1, 2)
                        .reshape(dim_res * h_tgt, dim_res * w_tgt, 3)
                        .contiguous()
                    )

                    if use_mode_2:
                        curr_chw = temp_output.permute(2, 0, 1)
                        if k == 0:
                            first_pass_face = curr_chw.clone()
                        else:
                            prev_chw = prev_face.permute(2, 0, 1)
                            curr_chw = self._fix_drift_and_texture(
                                curr_chw, prev_chw, first_pass_face
                            )
                            temp_output = curr_chw.permute(1, 2, 0)

                    input_face_affined = temp_output
                    output = torch.clamp(temp_output * 255.0, 0, 255)

                else:
                    input_face_disc = (
                        input_face_affined.permute(2, 0, 1).unsqueeze(0).contiguous()
                    )
                    swapper_output = torch.empty(
                        (1, 3, 256, 256),
                        dtype=torch.float32,
                        device=self.models_processor.get_effective_torch_device(),
                    )

                    self.models_processor.run_swapper_alphaface(
                        input_face_disc, latent, swapper_output
                    )

                    swapper_output = swapper_output.squeeze(0)
                    valid_output = torch.logical_and(
                        torch.isfinite(swapper_output).all(),
                        swapper_output.abs().mean() >= 1e-4,
                    )
                    swapper_output = torch.where(
                        valid_output,
                        swapper_output,
                        input_face_affined.permute(2, 0, 1),
                    )

                    if use_mode_2:
                        if k == 0:
                            first_pass_face = swapper_output.clone()
                        else:
                            swapper_output = self._fix_drift_and_texture(
                                swapper_output,
                                prev_face.permute(2, 0, 1),
                                first_pass_face,
                            )

                    input_face_affined = swapper_output.permute(1, 2, 0)
                    output = torch.clamp(input_face_affined * 255.0, 0, 255)

        # FW-QUAL-10: use GHOSTFACE_MODELS frozenset
        elif swapper_model in self.GHOSTFACE_MODELS:
            for k in range(itex):  # FW-QUAL-06: renamed k -> _
                prev_face = (
                    input_face_affined.clone()
                )  # save N-1 result before this pass
                input_face_disc = torch.mul(input_face_affined, 255.0).permute(2, 0, 1)
                input_face_disc = torch.div(input_face_disc.float(), 127.5)
                input_face_disc = torch.sub(input_face_disc, 1)
                input_face_disc = torch.unsqueeze(input_face_disc, 0).contiguous()
                swapper_output = torch.empty(
                    (1, 3, 256, 256),
                    dtype=torch.float32,
                    device=self.models_processor.get_effective_torch_device(),
                ).contiguous()

                self.models_processor.run_swapper_ghostface(
                    input_face_disc, latent, swapper_output, swapper_model
                )

                swapper_output = swapper_output[0]
                # FW-BUG-11: use abs().mean() instead of sum() for zero-output heuristic
                if swapper_output.abs().mean() < 0.01:
                    # input_face_affined is [H,W,3] in [0,1]; convert to the
                    # GhostFace [-1,1] CHW range that swapper_output uses.
                    swapper_output = input_face_affined.permute(2, 0, 1) * 2.0 - 1.0

                # --- MODE 2 ---
                if use_mode_2:
                    swapper_output = torch.add(torch.mul(swapper_output, 127.5), 127.5)
                    curr_chw = torch.div(swapper_output, 255.0)

                    if k == 0:
                        first_pass_face = curr_chw.clone()
                    else:
                        prev_chw = prev_face.permute(2, 0, 1)
                        curr_chw = self._fix_drift_and_texture(
                            curr_chw, prev_chw, first_pass_face
                        )

                    temp_output = curr_chw.permute(1, 2, 0)
                    prev_face = input_face_affined.clone()
                    input_face_affined = temp_output.clone()
                    output = torch.clamp(curr_chw.permute(1, 2, 0) * 255.0, 0, 255)

                # --- NORMAL MODE ---
                else:
                    if swapper_output.sum() < 1.0:
                        pass
                    swapper_output = swapper_output.permute(1, 2, 0)
                    swapper_output = torch.mul(swapper_output, 127.5)
                    swapper_output = torch.add(swapper_output, 127.5)

                    prev_face = input_face_affined.clone()
                    input_face_affined = swapper_output.clone()
                    input_face_affined = torch.div(input_face_affined, 255)

                    output = swapper_output.clone()
                    output = torch.clamp(output, 0, 255)

        elif swapper_model in self.HYPERSWAP_MODELS:
            for k in range(itex):
                prev_face = input_face_affined.clone()
                input_face_disc = torch.mul(input_face_affined, 255.0).permute(2, 0, 1)
                input_face_disc = torch.div(input_face_disc.float(), 127.5)
                input_face_disc = torch.sub(input_face_disc, 1)
                input_face_disc = torch.unsqueeze(input_face_disc, 0).contiguous()
                swapper_output = torch.empty(
                    (1, 3, 256, 256),
                    dtype=torch.float32,
                    device=self.models_processor.get_effective_torch_device(),
                ).contiguous()

                self.models_processor.run_hyperswap(
                    input_face_disc,
                    latent,
                    swapper_output,
                    swapper_model,
                    mask_output=native_mask_out,
                )

                swapper_output = swapper_output[0]
                if swapper_output.abs().mean() < 0.01:
                    swapper_output = input_face_affined.permute(2, 0, 1) * 2.0 - 1.0

                if use_mode_2:
                    swapper_output = torch.add(torch.mul(swapper_output, 127.5), 127.5)
                    curr_chw = torch.div(swapper_output, 255.0)

                    if k == 0:
                        first_pass_face = curr_chw.clone()
                    else:
                        prev_chw = prev_face.permute(2, 0, 1)
                        curr_chw = self._fix_drift_and_texture(
                            curr_chw, prev_chw, first_pass_face
                        )

                    temp_output = curr_chw.permute(1, 2, 0)
                    prev_face = input_face_affined.clone()
                    input_face_affined = temp_output.clone()
                    output = torch.clamp(curr_chw.permute(1, 2, 0) * 255.0, 0, 255)
                else:
                    if swapper_output.sum() < 1.0:
                        pass
                    swapper_output = swapper_output.permute(1, 2, 0)
                    swapper_output = torch.mul(swapper_output, 127.5)
                    swapper_output = torch.add(swapper_output, 127.5)

                    prev_face = input_face_affined.clone()
                    input_face_affined = swapper_output.clone()
                    input_face_affined = torch.div(input_face_affined, 255)

                    output = swapper_output.clone()
                    output = torch.clamp(output, 0, 255)

        elif swapper_model in self.BLENDSWAP_MODELS:
            for k in range(itex):
                prev_face = input_face_affined.clone()
                t_rgb = (
                    input_face_affined.permute(2, 0, 1)
                    .unsqueeze(0)
                    .float()
                    .contiguous()
                )
                src_rgb = latent if latent.dim() == 4 else latent.unsqueeze(0)
                src_rgb = src_rgb.contiguous()
                swapper_output = torch.empty(
                    (1, 3, 256, 256),
                    dtype=torch.float32,
                    device=self.models_processor.get_effective_torch_device(),
                ).contiguous()
                self.models_processor.run_blendswap(t_rgb, src_rgb, swapper_output)
                swapper_output = swapper_output[0]
                if swapper_output.abs().mean() < 0.01:
                    swapper_output = input_face_affined.permute(2, 0, 1)

                if use_mode_2:
                    swapper_output = swapper_output.clamp(0, 1)
                    curr_chw = swapper_output.clone()
                    if k == 0:
                        first_pass_face = curr_chw.clone()
                    else:
                        prev_chw = prev_face.permute(2, 0, 1)
                        curr_chw = self._fix_drift_and_texture(
                            curr_chw, prev_chw, first_pass_face
                        )
                    temp_output = curr_chw.permute(1, 2, 0)
                    prev_face = input_face_affined.clone()
                    input_face_affined = temp_output.clone()
                    output = torch.clamp(curr_chw.permute(1, 2, 0) * 255.0, 0, 255)
                else:
                    swapper_output = swapper_output.permute(1, 2, 0)
                    prev_face = input_face_affined.clone()
                    input_face_affined = swapper_output.clone()
                    output = swapper_output.clone()
                    output = torch.mul(output, 255)
                    output = torch.clamp(output, 0, 255)

        elif swapper_model in self.UNIFACE_MODELS:
            for k in range(itex):
                prev_face = input_face_affined.clone()
                chw_rgb = input_face_affined.permute(2, 0, 1)
                t_norm = (
                    v2.functional.normalize(
                        chw_rgb,
                        (0.5, 0.5, 0.5),
                        (0.5, 0.5, 0.5),
                        inplace=False,
                    )
                    .unsqueeze(0)
                    .contiguous()
                )
                src_rgb = latent if latent.dim() == 4 else latent.unsqueeze(0)
                src_rgb = src_rgb.contiguous()
                swapper_output = torch.empty(
                    (1, 3, 256, 256),
                    dtype=torch.float32,
                    device=self.models_processor.get_effective_torch_device(),
                ).contiguous()
                self.models_processor.run_uniface(t_norm, src_rgb, swapper_output)
                swapper_output = torch.squeeze(swapper_output)
                swapper_output = torch.add(torch.mul(swapper_output, 0.5), 0.5)
                if swapper_output.abs().mean() < 0.01:
                    swapper_output = input_face_affined.permute(2, 0, 1)

                if use_mode_2:
                    if k == 0:
                        first_pass_face = swapper_output.clone()
                    else:
                        prev_chw = prev_face.permute(2, 0, 1)
                        swapper_output = self._fix_drift_and_texture(
                            swapper_output, prev_chw, first_pass_face
                        )
                    temp_output = swapper_output.permute(1, 2, 0)
                    prev_face = input_face_affined.clone()
                    input_face_affined = temp_output.clone()
                    output = torch.clamp(temp_output * 255.0, 0, 255)
                else:
                    swapper_output = swapper_output.permute(1, 2, 0)
                    prev_face = input_face_affined.clone()
                    input_face_affined = swapper_output.clone()
                    output = swapper_output.clone()
                    output = torch.mul(output, 255)
                    output = torch.clamp(output, 0, 255)

        elif swapper_model in self.REHIFACE_MODELS:
            for k in range(itex):
                prev_face = input_face_affined.clone()
                input_face_disc = torch.mul(input_face_affined, 255.0).permute(2, 0, 1)
                input_face_disc = torch.div(input_face_disc.float(), 127.5)
                input_face_disc = torch.sub(input_face_disc, 1)
                input_face_disc = torch.unsqueeze(input_face_disc, 0).contiguous()
                swapper_output = torch.empty(
                    (1, 3, 256, 256),
                    dtype=torch.float32,
                    device=self.models_processor.get_effective_torch_device(),
                ).contiguous()

                self.models_processor.run_rehiface(
                    input_face_disc, latent, swapper_output
                )

                swapper_output = swapper_output[0]
                if swapper_output.abs().mean() < 0.01:
                    swapper_output = input_face_affined.permute(2, 0, 1) * 2.0 - 1.0

                if use_mode_2:
                    swapper_output = torch.add(torch.mul(swapper_output, 127.5), 127.5)
                    curr_chw = torch.div(swapper_output, 255.0)

                    if k == 0:
                        first_pass_face = curr_chw.clone()
                    else:
                        prev_chw = prev_face.permute(2, 0, 1)
                        curr_chw = self._fix_drift_and_texture(
                            curr_chw, prev_chw, first_pass_face
                        )

                    temp_output = curr_chw.permute(1, 2, 0)
                    prev_face = input_face_affined.clone()
                    input_face_affined = temp_output.clone()
                    output = torch.clamp(curr_chw.permute(1, 2, 0) * 255.0, 0, 255)
                else:
                    if swapper_output.sum() < 1.0:
                        pass
                    swapper_output = swapper_output.permute(1, 2, 0)
                    swapper_output = torch.mul(swapper_output, 127.5)
                    swapper_output = torch.add(swapper_output, 127.5)

                    prev_face = input_face_affined.clone()
                    input_face_affined = swapper_output.clone()
                    input_face_affined = torch.div(input_face_affined, 255)

                    output = swapper_output.clone()
                    output = torch.clamp(output, 0, 255)

        elif swapper_model == "CSCS":
            for k in range(itex):  # FW-QUAL-06: renamed k -> _
                prev_face = (
                    input_face_affined.clone()
                )  # save N-1 result before this pass
                input_face_disc = input_face_affined.permute(2, 0, 1)
                input_face_disc = v2.functional.normalize(
                    input_face_disc, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=False
                )
                input_face_disc = torch.unsqueeze(input_face_disc, 0).contiguous()
                swapper_output = torch.empty(
                    (1, 3, 256, 256),
                    dtype=torch.float32,
                    device=self.models_processor.get_effective_torch_device(),
                ).contiguous()

                self.models_processor.run_swapper_cscs(
                    input_face_disc, latent, swapper_output
                )

                swapper_output = torch.squeeze(swapper_output)
                swapper_output = torch.add(torch.mul(swapper_output, 0.5), 0.5)

                # --- MODE 2 ---
                if use_mode_2:
                    if k == 0:
                        first_pass_face = swapper_output.clone()
                    else:
                        prev_chw = prev_face.permute(2, 0, 1)
                        swapper_output = self._fix_drift_and_texture(
                            swapper_output, prev_chw, first_pass_face
                        )

                    temp_output = swapper_output.permute(1, 2, 0)
                    prev_face = input_face_affined.clone()
                    input_face_affined = temp_output.clone()
                    output = torch.clamp(temp_output * 255.0, 0, 255)

                # --- NORMAL MODE ---
                else:
                    swapper_output = swapper_output.permute(1, 2, 0)

                    prev_face = input_face_affined.clone()
                    input_face_affined = swapper_output.clone()

                    output = swapper_output.clone()
                    output = torch.mul(output, 255)
                    output = torch.clamp(output, 0, 255)

        elif swapper_model == "DeepFaceLive (DFM)" and dfm_model:
            # --- 1. DFM Resolution Detection (Deep Introspection) ---
            dfm_res = 256  # Fallback

            from collections import deque

            queue = deque([dfm_model])
            visited = set([id(dfm_model)])
            found_res = None

            while queue and not found_res:
                current = queue.popleft()
                if hasattr(current, "get_inputs") and callable(current.get_inputs):
                    try:
                        shape = current.get_inputs()[0].shape
                        for s in shape:
                            if isinstance(s, int) and s > 32 and s % 16 == 0:
                                found_res = s
                                break
                    except Exception:
                        pass

                if not found_res and hasattr(current, "__dict__"):
                    for k, v in current.__dict__.items():
                        if id(v) not in visited and not k.startswith("__"):
                            visited.add(id(v))
                            queue.append(v)

            if found_res:
                dfm_res = found_res
            elif hasattr(dfm_model, "_dfm_filename_fallback"):
                import re

                match = re.search(
                    r"(128|192|224|256|320|384|448|512)",
                    dfm_model._dfm_filename_fallback,
                )
                if match:
                    dfm_res = int(match.group(1))

            # --- 2. Strict Resize to preserve uint8 (Fixes CUDA White Square) ---
            if dfm_res != 512:
                dfm_input = v2.functional.resize(
                    original_face_512.float(),
                    [dfm_res, dfm_res],
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=True,
                ).to(original_face_512.dtype)
            else:
                dfm_input = original_face_512.clone()

            # --- 3. Synchronized DFM Inference ---
            # We use the new dfm_inference_lock to ensure thread-safety
            with self.models_processor.dfm_inference_lock:
                # PRE-SYNC: Ensure GPU input is ready
                if self.models_processor.device == "cuda":
                    cuda_sync.blocking_stream_sync()

                out_celeb, _, _ = dfm_model.convert(
                    dfm_input,
                    parameters["DFMAmpMorphSlider"] / 100,
                    rct=parameters["DFMRCTColorToggle"],
                )

            # Format security
            if isinstance(out_celeb, np.ndarray):
                out_celeb = torch.from_numpy(out_celeb).to(original_face_512.device)

            if getattr(out_celeb, "ndim", 0) != 3 or out_celeb.shape[2] != 3:
                print(
                    f"[WARN] DFM output shape unexpected: {out_celeb.shape}. Proceeding anyway."
                )

            # --- 4. Dynamic Value Scaling ---
            if out_celeb.max() > 2.0:
                out_celeb_float = out_celeb.float() / 255.0
            else:
                out_celeb_float = out_celeb.float()

            input_face_affined = out_celeb_float.clone()

            prev_face = out_celeb_float.clone()

            output = out_celeb_float * 255.0

        # FW-QUAL-08: warn when all tiles produced zero output (model returned blank).
        # Threshold 30.0 works for the unified [0,255] scale used by all models (incl. DFM after fix above).
        if output.abs().max() < 30.0:
            print(
                "[WARN] Swap model output near-zero for face — possible VRAM pressure"
            )

        output = output.permute(2, 0, 1)

        assert self.t512 is not None, (
            "t512 transform must be initialized before swapping"
        )
        swap = self.t512(output)
        return swap, prev_face

    def get_border_mask(self, parameters):
        """Creates the border fade mask based on sliders (1×128×128 float32 on model device).

        Each edge has its own blur amount. Older workspaces that only store the
        legacy ``BorderBlurSlider`` fall back to that single value for all edges.
        """
        device = self.models_processor.get_effective_torch_device()
        base_mask = torch.ones((1, 128, 128), dtype=torch.float32, device=device)

        if not parameters.get("BordermaskEnableToggle", False):
            return base_mask

        legacy_blur = int(parameters.get("BorderBlurSlider", 8))

        def _edge_blur(key: str) -> int:
            value = parameters.get(key, legacy_blur)
            try:
                return int(value)
            except (TypeError, ValueError):
                return legacy_blur

        top_blur = _edge_blur("TopBorderBlurSlider")
        bottom_blur = _edge_blur("BottomBorderBlurSlider")
        left_blur = _edge_blur("LeftBorderBlurSlider")
        right_blur = _edge_blur("RightBorderBlurSlider")

        cache_key = (
            str(device),
            int(parameters["BorderTopSlider"]),
            int(parameters["BorderLeftSlider"]),
            int(parameters["BorderRightSlider"]),
            int(parameters["BorderBottomSlider"]),
            top_blur,
            bottom_blur,
            left_blur,
            right_blur,
        )
        _bmc = self._border_mask_128_cache
        _hit = _bmc.get(cache_key)
        if _hit is not None:
            _bmc.move_to_end(cache_key)
            return _hit

        top = parameters["BorderTopSlider"]
        left = parameters["BorderLeftSlider"]
        right = 128 - parameters["BorderRightSlider"]
        bottom = 128 - parameters["BorderBottomSlider"]

        # P3-02: clamp border values instead of assert (assert is disabled under -O)
        left = max(0, min(left, 128))
        right = max(left, min(right, 128))
        top = max(0, min(top, 128))
        bottom = max(top, min(bottom, 128))

        mask_top = base_mask.clone()
        mask_top[:, :top, :] = 0
        mask_bottom = base_mask.clone()
        mask_bottom[:, bottom:, :] = 0
        mask_left = base_mask.clone()
        mask_left[:, :, :left] = 0
        mask_right = base_mask.clone()
        mask_right[:, :, right:] = 0

        def _apply_blur(mask: torch.Tensor, blur_amount: int) -> torch.Tensor:
            blur_kernel_size = blur_amount * 2 + 1
            if blur_kernel_size > 1:
                sigma_val = max(blur_amount * 0.15 + 0.1, 1e-6)
                gauss = self._get_cached_gaussian_blur(blur_kernel_size, sigma_val)
                return gauss(mask)
            return mask

        border_mask = (
            _apply_blur(mask_top, top_blur)
            * _apply_blur(mask_bottom, bottom_blur)
            * _apply_blur(mask_left, left_blur)
            * _apply_blur(mask_right, right_blur)
        )

        _bmc[cache_key] = border_mask
        if len(_bmc) > self._BORDER_MASK_128_CACHE_MAX:
            _bmc.popitem(last=False)
        return border_mask

    def get_dynamic_side_mask(
        self, yaw_deg, pitch_deg, height, width, device, parameters, kps_5, tform
    ):
        """
        Smart Profile Masking:
        Instead of a blind gradient, this uses the projected eye positions to ensure
        we NEVER mask the eyes. The vertical (pitch) fade is anchored to the projected
        mouth corners so the chin border softens without touching the lips.
        """
        mask = torch.ones((1, height, width), dtype=torch.float32, device=device)

        if not parameters.get("ProfileAngleMaskEnableToggle", False):
            return mask

        start_angle = parameters.get("ProfileAngleMaskThresholdSlider", 20)
        max_strength = parameters.get("ProfileAngleMaskStrengthSlider", 100) / 100.0

        if tform is not None:
            kps_proj = tform(kps_5)
            le_x = kps_proj[0][0]
            re_x = kps_proj[1][0]
            mouth_y = (kps_proj[3][1] + kps_proj[4][1]) / 2.0
        else:
            le_x = width * 0.35
            re_x = width * 0.65
            mouth_y = height * 0.75

        le_x_norm = np.clip(le_x / width, 0.0, 1.0)
        re_x_norm = np.clip(re_x / width, 0.0, 1.0)
        mouth_y_norm = np.clip(mouth_y / height, 0.0, 1.0)
        eye_safety_margin = 0.05
        mouth_safety_margin = 0.08

        abs_yaw = abs(yaw_deg)
        if abs_yaw > start_angle:
            angle_excess = max(0, abs_yaw - start_angle)
            strength_yaw = min(angle_excess / 45.0, 1.0) * max_strength
            linspace_x = torch.linspace(0, 1, width, device=device).view(1, 1, width)

            if yaw_deg > 0:
                # Looking Right -> Mask Left side
                fade_end = max(0.0, le_x_norm - eye_safety_margin)
                if fade_end > 0.05:
                    grad_yaw = torch.clamp(linspace_x / fade_end, 0, 1)
                    grad_yaw = 1.0 - (1.0 - grad_yaw) * strength_yaw
                    mask = mask * grad_yaw
            else:
                # Looking Left -> Mask Right side
                fade_start = min(1.0, re_x_norm + eye_safety_margin)
                if fade_start < 0.95:
                    grad_yaw = torch.clamp(
                        (linspace_x - fade_start) / (1.0 - fade_start), 0, 1
                    )
                    grad_yaw = 1.0 - grad_yaw
                    mask_r = torch.ones_like(linspace_x)
                    mask_r[linspace_x > fade_start] = 1.0 - (
                        (linspace_x[linspace_x > fade_start] - fade_start)
                        / (1.0 - fade_start)
                    )
                    grad_yaw = 1.0 - (1.0 - mask_r) * strength_yaw
                    mask = mask * grad_yaw

        abs_pitch = abs(pitch_deg)
        if abs_pitch > start_angle:
            angle_excess = max(0, abs_pitch - start_angle)
            strength_pitch = min(angle_excess / 45.0, 1.0) * max_strength
            fade_start = min(1.0, float(mouth_y_norm) + mouth_safety_margin)
            if fade_start < 0.95:
                linspace_y = torch.linspace(0, 1, height, device=device).view(
                    1, height, 1
                )
                grad_pitch = torch.clamp(
                    (linspace_y - fade_start) / (1.0 - fade_start), 0, 1
                )
                mask = mask * (1.0 - grad_pitch * strength_pitch)

        return mask

    @staticmethod
    def _face_restorer_skip_for_small_face(
        parameters: dict, tform_scale: float
    ) -> bool:
        """True when user enabled gate and alignment scale ≥ threshold (small face in frame)."""
        if not parameters.get("FaceRestorerSkipSmallFaceToggle", False):
            return False
        try:
            s = float(tform_scale)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(s):
            return False
        raw_thr = parameters.get("FaceRestorerSmallFaceScaleGeDecimalSlider", "2.0")
        try:
            thr = float(raw_thr)
        except (TypeError, ValueError):
            thr = 2.0
        return s >= thr

    def _is_live_stream_face_input(self) -> bool:
        try:
            return self.video_processor.file_type in ("webcam", "screen")
        except Exception:
            return False

    @staticmethod
    def _face_restorer_effective_type(
        parameters: dict,
        base_type: str,
        tform_scale: float,
        *,
        is_live_stream: bool,
    ) -> str:
        """Optionally replace restorer with GPEN-256 Fast* for live/small-face (item 3 path)."""
        if base_type == "OSDFace":
            return base_type
        if not parameters.get("FaceRestorerUltraLightOnnxToggle", False):
            return base_type
        if base_type in (
            "GPEN-256 Fast (128→256)",
            "GPEN-256 Fast FP16 (128→256)",
        ):
            return base_type
        prefer_fp16 = parameters.get("FaceRestorerUltraLightPreferFp16Toggle", True)
        fast = (
            "GPEN-256 Fast FP16 (128→256)" if prefer_fp16 else "GPEN-256 Fast (128→256)"
        )
        on_live = bool(parameters.get("FaceRestorerUltraLightOnLiveToggle", True))
        on_small = bool(
            parameters.get("FaceRestorerUltraLightOnSmallFaceToggle", False)
        )
        try:
            thr = float(
                parameters.get("FaceRestorerUltraLightScaleGeDecimalSlider", 2.0)
            )
        except (TypeError, ValueError):
            thr = 2.0
        try:
            s = float(tform_scale)
        except (TypeError, ValueError):
            s = float("nan")
        small_hit = on_small and math.isfinite(s) and s >= thr
        live_hit = on_live and is_live_stream
        if live_hit or small_hit:
            return fast
        return base_type

    def _apply_restorer_with_auto(
        self,
        swap: torch.Tensor,
        swap2: torch.Tensor,
        swap_original2: torch.Tensor,
        original_face_512: torch.Tensor,
        mask_forcalc_512: torch.Tensor,
        parameters: dict,
        tform_scale: float,
        debug: bool,
        debug_info: dict,
        slot_id: int,
        param_bucket_id: int | None = None,
    ) -> torch.Tensor:
        """
        FW-QUAL-01/02: Shared helper for Restoration-2 auto-blend logic.

        Applies auto sharpness-driven alpha blending (or Gaussian blur fallback)
        between `swap_original2` (pre-restorer) and `swap2` (post-restorer).
        When auto mode is disabled, applies a simple weighted blend.

        Args:
            swap:             Current swap tensor (not used directly, but returned as output).
            swap2:            Restorer output tensor.
            swap_original2:   Snapshot of swap *before* restorer was applied.
            original_face_512: Original face tensor (used by face_restorer_auto).
            mask_forcalc_512: Mask tensor for sharpness calculation.
            parameters:       Per-face parameters dict.
            tform_scale:      Similarity-transform scale (used as scale_factor).
            debug:            Whether debug mode is active.
            debug_info:       Mutable dict for debug annotations; key is f'Restore2_{slot_id}'.
            slot_id:          Restorer slot identifier (2 for both callers).

        Returns:
            Updated swap tensor after blending.
        """
        debug_key = f"Restore2_{slot_id}"
        if parameters["FaceRestorerAutoEnable2Toggle"]:
            alpha_restorer2 = float(parameters["FaceRestorerBlend2Slider"]) / 100.0
            adjust_sharpness2 = float(parameters["FaceRestorerAutoSharpAdjust2Slider"])
            scale_factor2 = round(tform_scale, 2)
            automasktoggle2 = parameters["FaceRestorerAutoMask2EnableToggle"]
            automaskadjust2 = parameters[
                "FaceRestorerAutoSharpMask2AdjustDecimalSlider"
            ]
            automaskblur2 = 2

            alpha_auto2, blur_value2 = self.face_restorer_auto(
                original_face_512,
                swap_original2,
                swap2,
                alpha_restorer2,
                adjust_sharpness2,
                scale_factor2,
                debug,
                mask_forcalc_512,
                automasktoggle2,
                automaskadjust2,
                automaskblur2,
                hold=self._auto_restore_hold_key(
                    parameters, 2, param_bucket_id, scale_factor2
                ),
            )

            if blur_value2 > 0:
                kernel_size = 2 * blur_value2 + 1
                sigma = blur_value2 * 0.1
                swap = self._get_cached_gaussian_blur(kernel_size, sigma)(
                    swap_original2.float()
                )
                debug_info[debug_key] = f": {-blur_value2:.2f}"
            elif isinstance(alpha_auto2, torch.Tensor):
                swap = swap2 * alpha_auto2 + swap_original2 * (1 - alpha_auto2)
            elif alpha_auto2 != 0:
                swap = swap2 * alpha_auto2 + swap_original2 * (1 - alpha_auto2)
                if debug:
                    debug_info[debug_key] = f": {alpha_auto2 * 100:.2f}"
            else:
                swap = swap_original2
                if debug:
                    debug_info[debug_key] = f": {alpha_auto2 * 100:.2f}"
        else:
            alpha_restorer2 = float(parameters["FaceRestorerBlend2Slider"]) / 100.0
            swap = (
                torch.lerp(swap_original2.float(), swap2.float(), alpha_restorer2)
                .to(swap2.dtype)
                .contiguous()
            )
        return swap

    # ------------------------------------------------------------------
    # Mouth action detection helper
    # ------------------------------------------------------------------
    def _detect_mouth_action_score(
        self,
        face_bbox: "np.ndarray | None" = None,
        vr_crop_chw: "torch.Tensor | np.ndarray | None" = None,
    ) -> "float | None":
        """Run the mouth action detector on a face-region crop.

        For standard mode pass ``face_bbox`` ([x1,y1,x2,y2]) — the function crops
        ``self.frame`` at 2× scale around the bbox so the head and mouth surroundings
        are included without flooding the model with irrelevant background.

        For VR180 mode pass ``vr_crop_chw`` (the 512×512 perspective crop tensor) —
        that image is already a focused face region and is used directly.

        Falls back to the full frame when neither argument is supplied.

        Returns a positive float on detection, or None (no detection) so that the
        MouthOpennessState occlusion-timeout can bridge short missed-frame gaps.
        """
        from app.processors.mouth_action_detector import MouthActionDetector

        detector = MouthActionDetector.get()
        if not detector.available:
            if not getattr(self, "_mouth_action_detector_warned", False):
                err = detector.load_error or "unknown error"
                print(f"[WARN] Mouth action detector unavailable: {err}")
                self._mouth_action_detector_warned = True
            return None

        if vr_crop_chw is not None:
            # VR perspective crop — already CHW, convert to numpy if needed
            if isinstance(vr_crop_chw, torch.Tensor):
                img_chw_np = vr_crop_chw.cpu().numpy().astype(np.uint8)
            else:
                img_chw_np = np.asarray(vr_crop_chw, dtype=np.uint8)
        elif face_bbox is not None and self.frame is not None:
            # Standard mode — crop self.frame (HWC) at 2× scale around the face bbox
            fh, fw = self.frame.shape[:2]
            x1 = float(face_bbox[0])
            y1 = float(face_bbox[1])
            x2 = float(face_bbox[2])
            y2 = float(face_bbox[3])
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            half_w = x2 - x1  # 2× scale → full bbox width as half-extent
            half_h = y2 - y1
            crop_x1 = max(0, int(cx - half_w))
            crop_y1 = max(0, int(cy - half_h))
            crop_x2 = min(fw, int(cx + half_w))
            crop_y2 = min(fh, int(cy + half_h))
            if isinstance(self.frame, GpuFrame):
                crop_hwc = self.frame.region(crop_y1, crop_y2, crop_x1, crop_x2)
            else:
                crop_hwc = self.frame[crop_y1:crop_y2, crop_x1:crop_x2]
            if crop_hwc.size == 0:
                return None
            img_chw_np = np.transpose(crop_hwc, (2, 0, 1))
        else:
            # Fallback — full frame
            full = self.frame.rgb() if isinstance(self.frame, GpuFrame) else self.frame
            img_chw_np = np.transpose(full, (2, 0, 1))

        raw_score = detector.score(img_chw_np)

        # Return None on no detection so the state machine uses the occlusion grace period
        return raw_score if raw_score > 0.0 else None

    def _resolve_swap_source_embedding(
        self,
        target_face: "widget_components.TargetFaceCardButton",
        arcface_model: str,
        control: dict,
        *,
        reaging_on: bool = False,
        aged_embedding: dict | None = None,
    ) -> np.ndarray | None:
        """Source ArcFace for swap: merged assignment, or lazy compute from input cards.

        ``assigned_input_embedding`` only contains models present when faces were
        imported (e.g. Inswapper128ArcFace). Swappers like CSCS need CSCSArcFace;
        without this fallback ``s_e`` stays None and swap_core skips swapping silently.
        """
        s_e: np.ndarray | None = None
        if reaging_on and aged_embedding:
            s_e = aged_embedding.get(arcface_model)
        else:
            s_e = target_face.assigned_input_embedding.get(arcface_model)

        def _usable(e: np.ndarray | None) -> bool:
            if e is None or not isinstance(e, np.ndarray) or e.size == 0:
                return False
            if np.isnan(e).any() or np.isinf(e).any():
                return False
            return True

        if _usable(s_e):
            return s_e

        if reaging_on and aged_embedding:
            return None

        if not target_face.assigned_input_faces:
            return None

        embs: list[np.ndarray] = []
        for iid in target_face.assigned_input_faces:
            ib = self.main_window.input_faces.get(iid)
            if ib is None:
                continue
            e = ib.get_embedding(arcface_model)
            if isinstance(e, np.ndarray) and e.size > 0 and not np.isnan(e).any():
                embs.append(e)
        if not embs:
            return None

        print(
            f"[INFO] Swap source: computed '{arcface_model}' from input face(s) "
            f"(not stored at import).",
            flush=True,
        )
        if control.get("EmbMergeMethodSelection") == "Median":
            return np.median(embs, axis=0)
        return np.mean(embs, axis=0)

    def _compute_blendswap_source_rgb112(
        self,
        *,
        target_face: "widget_components.TargetFaceCardButton | None" = None,
        input_face: "widget_components.InputFaceCardButton | None" = None,
    ) -> torch.Tensor | None:
        """ArcFace-112 aligned source crop, RGB float NCHW ``(1, 3, 112, 112)`` in ``[0, 1]``."""
        ib = input_face
        if ib is None and target_face is not None and target_face.assigned_input_faces:
            _fid = next(iter(target_face.assigned_input_faces.keys()))
            ib = self.main_window.input_faces.get(_fid)
        if ib is None:
            return None
        kps = ib.embedding_store.get("kps_5")
        if (
            kps is None
            or not isinstance(kps, np.ndarray)
            or kps.size < 10
            or not ib.media_path
            or not os.path.isfile(str(ib.media_path))
        ):
            return None
        frame_bgr = read_image_file(ib.media_path)
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        dev = self.models_processor.get_effective_torch_device()
        chw_bgr = (
            torch.from_numpy(np.ascontiguousarray(frame_bgr.transpose(2, 0, 1)))
            .to(dev)
            .float()
        )
        dst = np.squeeze(
            faceutil.get_arcface_template(112, "arcface112"), axis=0
        ).astype(np.float64)
        tform = faceutil.similarity_transform_from_correspondences(
            kps.astype(np.float64), dst
        )
        M = torch.from_numpy(tform.params[0:2]).float().unsqueeze(0).to(dev)
        warped = kgm.warp_affine(
            chw_bgr.unsqueeze(0),
            M,
            dsize=(112, 112),
            mode="bilinear",
            align_corners=True,
        ).squeeze(0)
        warped_u8 = torch.clamp(warped, 0, 255).to(torch.uint8)
        rgb = warped_u8[[2, 1, 0], :, :].float() / 255.0
        return rgb.unsqueeze(0).contiguous()

    def _compute_uniface_source_rgb256(
        self,
        *,
        target_face: "widget_components.TargetFaceCardButton | None" = None,
        input_face: "widget_components.InputFaceCardButton | None" = None,
    ) -> torch.Tensor | None:
        """FFHQ 256² source crop (FaceFusion uniface), RGB NCHW ``(1, 3, 256, 256)`` in ``[0, 1]``."""
        ib = input_face
        if ib is None and target_face is not None and target_face.assigned_input_faces:
            _fid = next(iter(target_face.assigned_input_faces.keys()))
            ib = self.main_window.input_faces.get(_fid)
        if ib is None:
            return None
        kps = ib.embedding_store.get("kps_5")
        if (
            kps is None
            or not isinstance(kps, np.ndarray)
            or kps.size < 10
            or not ib.media_path
            or not os.path.isfile(str(ib.media_path))
        ):
            return None
        frame_bgr = read_image_file(ib.media_path)
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        dev = self.models_processor.get_effective_torch_device()
        chw_bgr = (
            torch.from_numpy(np.ascontiguousarray(frame_bgr.transpose(2, 0, 1)))
            .to(dev)
            .float()
        )
        dst = self.models_processor.FFHQ_kps.astype(np.float64) * (256.0 / 512.0)
        tform = faceutil.similarity_transform_from_correspondences(
            kps.astype(np.float64), dst
        )
        M = torch.from_numpy(tform.params[0:2]).float().unsqueeze(0).to(dev)
        warped = kgm.warp_affine(
            chw_bgr.unsqueeze(0),
            M,
            dsize=(256, 256),
            mode="bilinear",
            align_corners=True,
        ).squeeze(0)
        warped_u8 = torch.clamp(warped, 0, 255).to(torch.uint8)
        rgb = warped_u8[[2, 1, 0], :, :].float() / 255.0
        return rgb.unsqueeze(0).contiguous()

    # ------------------------------------------------------------------
    # Auto-Mouth Expression helper
    # ------------------------------------------------------------------
    def _apply_auto_mouth(
        self,
        params: dict,
        target_fb: Any,
        face_bbox: "np.ndarray | None" = None,
        vr_crop_chw: "torch.Tensor | np.ndarray | None" = None,
    ) -> dict:
        """Check auto-mouth state and, if active, return a modified params dict
        using Simple-mode lip transfer (same quality path as 'Restore The Lips').

        Returns *params* unchanged (same object, zero allocation) when the
        feature is disabled or not yet triggered.
        """
        if not params.get("AutoMouthExpressionEnableToggle", False):
            return params

        from app.processors.mouth_openness import MouthOpennessState

        _alpha = params.get("AutoMouthEMAAlphaDecimalSlider", 0.65)
        _threshold = params.get("AutoMouthOpenThresholdDecimalSlider", 0.50)

        # Run detection on the face-region crop for this specific face.
        # None = no detection; triggers occlusion grace period in state machine.
        _ratio: "float | None" = self._detect_mouth_action_score(
            face_bbox=face_bbox, vr_crop_chw=vr_crop_chw
        )

        # Defensive: handle stale button objects that predate this attribute
        _state: "MouthOpennessState | None" = getattr(
            target_fb, "mouth_openness_state", None
        )
        if _state is None:
            target_fb.mouth_openness_state = MouthOpennessState()
            _state = target_fb.mouth_openness_state

        _auto_active, _ema_value = _state.update(_ratio, _alpha, _threshold)

        if _auto_active:
            # Smart gate: respect user's expression restorer when they already have
            # lip transfer active. Only skip auto-mouth when the user is explicitly
            # driving lip motion so we don't override their settings silently.
            _user_mode = params.get("FaceExpressionModeSelection", "Advanced")
            _user_region = str(
                params.get("FaceExpressionAnimationRegionSelection", "all")
            )
            _user_has_lip_transfer = params.get(
                "FaceExpressionEnableBothToggle", False
            ) and (
                (
                    _user_mode == "Advanced"
                    and params.get("FaceExpressionLipsToggle", False)
                )
                or (
                    _user_mode == "Simple"
                    and ("lips" in _user_region or "all" in _user_region)
                )
            )
            if _user_has_lip_transfer:
                return params

            _base_strength = params.get(
                "AutoMouthExpressionStrengthDecimalSlider", 1.00
            )
            _normalize = params.get("AutoMouthNormalizeLipsToggle", True)
            _region = params.get("AutoMouthAnimationRegionSelection", "lips")

            # Proportional strength: ramp from 0 at threshold to full at threshold + ramp_range.
            # This produces a smooth fade-in instead of a binary snap-on.
            _ramp_range = max(_threshold * 0.5, 0.04)
            _proportion = min(1.0, max(0.0, (_ema_value - _threshold) / _ramp_range))
            _strength = _base_strength * _proportion

            # Skip the restorer entirely when strength is negligible — avoids a full
            # landmark-detection + warp-decode cycle with no visible output change.
            if _strength < 0.01:
                return params

            _p = dict(params)
            # Simple mode uses lp_retarget_lip internally via the normalize path —
            # this is the same high-quality path as the manual "Restore The Lips" toggle.
            _p["FaceExpressionEnableBothToggle"] = True
            _p["FaceExpressionModeSelection"] = "Simple"
            _p["FaceExpressionBeforeTypeSelection"] = "Beginning"
            _p["FaceExpressionAnimationRegionSelection"] = _region
            _p["FaceExpressionFriendlyFactorDecimalSlider"] = _strength
            # FaceExpressionNormalizeLipsEnableToggle is the correct Simple-mode key.
            _p["FaceExpressionNormalizeLipsEnableToggle"] = _normalize
            # Pin normalize threshold to ensure lp_retarget_lip always fires when
            # auto-mouth is active, regardless of the user's slider value.
            _p["FaceExpressionNormalizeLipsThresholdDecimalSlider"] = 0.03
            # Pin neutral factor to 1.0 so _strength alone controls intensity.
            # Without this, the user's neutral slider would silently dampen auto-mouth.
            _p["FaceExpressionNeutralDecimalSlider"] = 1.0
            # Explicitly set the Advanced-mode toggle keys that swap_core checks with
            # bare [] access. Plain dict copies may be missing these keys on the first
            # frame for a new face (before ParametersDict has resolved them from defaults).
            _p["FaceExpressionLipsToggle"] = False  # Simple mode; avoid KeyError
            _p["FaceExpressionEyesToggle"] = False
            _p["FaceExpressionBrowsToggle"] = False
            _p["FaceExpressionGeneralToggle"] = False
            # Do not force FaceParser / mouth dilations here: FaceParser_mask reduces
            # swap strength inside mouth/lip regions (see face_masks.py), which made
            # the original target mouth show through ("hole") while auto-mouth runs.
            # Users who want parser-based mouth tuning can enable Face Parser on the
            # Face Swap tab; Auto Mouth * sliders remain in the UI for manual presets.
            return _p

        return params

    def _effective_restore_eyes_blend_alpha(
        self,
        base_blend_alpha: float,
        parameters: dict,
        kps_all_crop: np.ndarray | None,
        track_id: int,
        original_face_512: torch.Tensor | None = None,
        dst_kps_5: np.ndarray | None = None,
    ) -> float:
        """Reduce eyes blend alpha (favor target eyes) when blink is likely.

        Combines (optional) 203-point LivePortrait-style ratios with (optional) Laplacian
        texture on the **target** aligned face near kps_5 eye centers — helps when
        landmarks miss a blink. No Expression Restorer required.
        """
        smart_on = parameters.get(
            "RestoreEyesSmartCloseEnableToggle", False
        ) or parameters.get("BlinkAwareEyeMaskEnableToggle", False)
        if not smart_on:
            return base_blend_alpha

        tid = int(track_id)
        ref = 0.34
        close_lm = 0.0
        r_sm: float | None = None

        if kps_all_crop is not None and len(kps_all_crop) >= 203:
            lm = np.asarray(kps_all_crop[:203], dtype=np.float32)
            ratios = faceutil.calc_eye_close_ratio(lm[None])
            raw_l = float(ratios[0, 0])
            raw_r = float(ratios[0, 1])

            sm = float(parameters.get("RestoreEyesSmartCloseSmoothSlider", 42))
            sm = max(5.0, min(95.0, sm)) / 100.0

            prev = self._restore_eyes_close_ema.get(tid)
            if prev is None:
                pair = (raw_l, raw_r)
            else:
                pl, pr = prev
                pair = (sm * raw_l + (1.0 - sm) * pl, sm * raw_r + (1.0 - sm) * pr)
            self._restore_eyes_close_ema[tid] = pair

            r_sm = float(min(pair[0], pair[1]))
            span = 0.13
            close_lm = float(np.clip((ref - r_sm) / span, 0.0, 1.0))

        w_px = float(parameters.get("RestoreEyesSmartClosePixelAssistSlider", 0))
        w_px = max(0.0, min(100.0, w_px)) / 100.0
        close_px = 0.0
        if (
            w_px > 0.0
            and original_face_512 is not None
            and dst_kps_5 is not None
            and original_face_512.dim() == 3
        ):
            el_t, er_t = faceutil.laplacian_eye_pair_energy_torch(
                original_face_512, dst_kps_5
            )
            e_l = float(el_t.item())
            e_r = float(er_t.item())
            e_dual = min(e_l, e_r)
            e_max = max(e_l, e_r, 1e-6)
            pm = self._restore_eyes_close_pix_max.get(tid)
            if pm is None or pm < 1e-8:
                pm = max(e_max, 1e-4)
            if r_sm is not None and r_sm > ref:
                pm = 0.88 * pm + 0.12 * e_max
            else:
                pm = 0.997 * pm + 0.003 * e_max
            self._restore_eyes_close_pix_max[tid] = float(pm)
            close_px = float(np.clip(1.0 - e_dual / (pm + 1e-6), 0.0, 1.0))

        if close_lm <= 0.0 and close_px <= 0.0 and w_px <= 0.0:
            if kps_all_crop is None or len(kps_all_crop) < 203:
                return base_blend_alpha

        close_k = max(close_lm, w_px * close_px)

        if len(self._restore_eyes_close_ema) > self._RESTORE_EYES_CLOSE_EMA_MAX:
            for k in list(self._restore_eyes_close_ema.keys()):
                if k != tid:
                    self._restore_eyes_close_ema.pop(k, None)
                    self._restore_eyes_close_pix_max.pop(k, None)
                    if (
                        len(self._restore_eyes_close_ema)
                        <= self._RESTORE_EYES_CLOSE_EMA_MAX
                    ):
                        break
        if len(self._restore_eyes_close_pix_max) > self._RESTORE_EYES_CLOSE_EMA_MAX:
            for k in list(self._restore_eyes_close_pix_max.keys()):
                if k != tid:
                    self._restore_eyes_close_pix_max.pop(k, None)
                    self._restore_eyes_close_ema.pop(k, None)
                    if (
                        len(self._restore_eyes_close_pix_max)
                        <= self._RESTORE_EYES_CLOSE_EMA_MAX
                    ):
                        break

        strength = float(parameters.get("RestoreEyesSmartCloseAmountSlider", 65))
        strength = max(0.0, min(100.0, strength)) / 100.0

        out = base_blend_alpha * (1.0 - strength * close_k)
        return float(max(0.001, min(1.0, out)))

    @staticmethod
    def _secondary_swapper_requested(parameters: dict) -> bool:
        return bool(parameters.get("SecondarySwapperEnableToggle", False))

    @staticmethod
    def _secondary_blend_alpha(parameters: dict) -> float:
        try:
            return max(
                0.0,
                min(
                    1.0,
                    float(parameters.get("SecondarySwapperBlendAmountSlider", 50))
                    / 100.0,
                ),
            )
        except (TypeError, ValueError):
            return 0.5

    @classmethod
    def _secondary_pair_allowed(
        cls, primary: str, secondary: str, parameters: dict
    ) -> bool:
        arc = cls._SECONDARY_SWAPPER_ARCFACE_MODELS
        pix = cls.HYPERSWAP_MODELS
        if primary not in arc and primary not in pix:
            return False
        if secondary not in arc and secondary not in pix:
            return False
        if primary in pix or secondary in pix:
            return bool(
                parameters.get("SecondarySwapperHyperSwapMixEnableToggle", False)
            )
        return True

    @classmethod
    def _alignment_only_256(cls, swapper_model: str, parameters: dict) -> bool:
        """Skip 384/128 crops only when every swapper that will run is AlphaFace."""
        if swapper_model != "AlphaFace":
            return False
        if not cls._secondary_swapper_requested(parameters):
            return True
        return parameters.get("SecondarySwapModelSelection", "AlphaFace") == "AlphaFace"

    def _swapper_source_images_if_needed(
        self,
        parameters: dict,
        swap_on: bool,
        *,
        target_face=None,
        input_face=None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Prefetch BlendSwap/UniFace source crops for primary or secondary."""
        if not swap_on:
            return None, None
        models = {str(parameters.get("SwapModelSelection", ""))}
        if self._secondary_swapper_requested(parameters):
            models.add(str(parameters.get("SecondarySwapModelSelection", "")))
        blendswap = None
        uniface = None
        if models & self.BLENDSWAP_MODELS:
            blendswap = self._compute_blendswap_source_rgb112(
                target_face=target_face, input_face=input_face
            )
        if models & self.UNIFACE_MODELS:
            uniface = self._compute_uniface_source_rgb256(
                target_face=target_face, input_face=input_face
            )
        return blendswap, uniface

    def _secondary_swapper_runtime_parameters(
        self, parameters: dict, sec_model: str, tform
    ) -> tuple[dict, bool, float]:
        """Copy per-face params with secondary model/resolution/strength mapped in."""
        sec_parameters = copy_mapping_data(parameters)
        sec_res_choice = str(parameters.get("SecondarySwapperResSelection", "Auto"))
        sec_parameters["SwapModelSelection"] = sec_model
        sec_parameters["SwapperResSelection"] = sec_res_choice
        sec_parameters["AlphaFaceResSelection"] = sec_res_choice

        use_instyle_512 = sec_res_choice == "512"
        if sec_res_choice == "Auto" and tform is not None:
            try:
                use_instyle_512 = float(tform.scale) <= 1.10
            except (TypeError, AttributeError, ValueError):
                use_instyle_512 = False
        sec_parameters["InStyleResAEnableToggle"] = use_instyle_512
        sec_parameters["InStyleResBEnableToggle"] = use_instyle_512
        sec_parameters["InStyleResCEnableToggle"] = use_instyle_512

        strength_enabled = bool(parameters.get("StrengthEnableToggle", False))
        if strength_enabled:
            sec_amount = float(parameters.get("SecondaryStrengthAmountSlider", 100))
        else:
            sec_amount = 100.0
        sec_parameters["StrengthEnableToggle"] = strength_enabled
        sec_parameters["StrengthAmountSlider"] = sec_amount
        return sec_parameters, strength_enabled, sec_amount

    def _apply_face_adj_to_affined(
        self, input_face_affined: torch.Tensor, dim: int, parameters: dict
    ) -> torch.Tensor:
        if not parameters.get("FaceAdjEnableToggle", False):
            return input_face_affined
        try:
            scale_val = 1.0 + float(parameters.get("FaceScaleAmountSlider", 0)) / 100.0
        except (TypeError, ValueError):
            return input_face_affined
        if scale_val == 1.0:
            return input_face_affined
        return v2.functional.affine(
            input_face_affined,
            0,
            (0, 0),
            scale_val,
            0,
            center=(dim * 128 / 2, dim * 128 / 2),
            interpolation=v2.InterpolationMode.BILINEAR,
        )

    def _secondary_preview_cache_key(
        self, parameters: dict, swapper_model: str
    ) -> tuple:
        """Inputs that change primary/secondary swap tensors (not blend amount/mode)."""
        return (
            str(swapper_model),
            str(parameters.get("SwapperResSelection", "")),
            str(parameters.get("AlphaFaceResSelection", "")),
            bool(parameters.get("InStyleResAEnableToggle", False)),
            bool(parameters.get("InStyleResBEnableToggle", False)),
            bool(parameters.get("InStyleResCEnableToggle", False)),
            str(parameters.get("SecondarySwapModelSelection", "")),
            str(parameters.get("SecondarySwapperResSelection", "")),
            bool(parameters.get("StrengthEnableToggle", False)),
            float(parameters.get("StrengthAmountSlider", 100)),
            float(parameters.get("SecondaryStrengthAmountSlider", 100)),
            bool(parameters.get("StrengthMode2EnableToggle", False)),
            bool(parameters.get("FaceAdjEnableToggle", False)),
            float(parameters.get("FaceScaleAmountSlider", 0)),
            bool(parameters.get("FaceLikenessEnableToggle", False)),
            float(parameters.get("FaceLikenessFactorDecimalSlider", 0)),
            str(parameters.get("FaceAlignmentInterpolation", "")),
            bool(parameters.get("SecondarySwapperHyperSwapMixEnableToggle", False)),
            float(parameters.get("PreSwapSharpnessDecimalSlider", 1.0)),
        )

    def _try_reuse_secondary_preview_cache(
        self, *, infer_key: tuple, face_bucket_id: int | None
    ) -> dict | None:
        if not self.is_single_frame:
            return None
        cache = getattr(self.video_processor, "_secondary_swap_preview_cache", None)
        if not isinstance(cache, dict):
            return None
        bucket = int(face_bucket_id) if face_bucket_id is not None else 0
        if (
            cache.get("frame_number") != self.frame_number
            or cache.get("face_bucket_id") != bucket
            or cache.get("infer_key") != infer_key
        ):
            return None
        return cache

    def _store_secondary_preview_cache(
        self,
        *,
        infer_key: tuple,
        face_bucket_id: int | None,
        primary: torch.Tensor,
        secondary: torch.Tensor | None,
        native_mask: torch.Tensor | None,
    ) -> None:
        if not self.is_single_frame:
            return
        bucket = int(face_bucket_id) if face_bucket_id is not None else 0
        payload: dict[str, Any] = {
            "frame_number": self.frame_number,
            "face_bucket_id": bucket,
            "infer_key": infer_key,
            "primary": primary.detach().cpu().contiguous().clone(),
            "secondary": None
            if secondary is None
            else secondary.detach().cpu().contiguous().clone(),
            "native_mask": None
            if native_mask is None
            else native_mask.detach().cpu().contiguous().clone(),
        }
        self.video_processor._secondary_swap_preview_cache = payload

    def _mix_secondary_swap_tensors(
        self,
        primary: torch.Tensor,
        secondary: torch.Tensor,
        parameters: dict,
    ) -> torch.Tensor:
        """Combine two CHW swap crops. Blend 0 is a no-op (caller should skip infer)."""
        alpha = self._secondary_blend_alpha(parameters)
        if alpha <= 0.0:
            return primary
        pri = self._ensure_swap_crop_chw(primary)
        sec = self._ensure_swap_crop_chw(secondary)
        if sec.shape[-2:] != pri.shape[-2:]:
            sec = self._get_cached_resize_bilinear_aa(
                int(pri.shape[-2]), int(pri.shape[-1])
            )(sec)
        mode = str(parameters.get("SecondarySwapperBlendModeSelection", "Linear"))
        p, p_255 = self._swap_crop_to_unit01(pri)
        s, _s_255 = self._swap_crop_to_unit01(sec)
        if parameters.get("SecondaryTextureOnlyEnableToggle", False):
            pri_255 = p * 255.0
            sec_255 = s * 255.0
            mixed_255 = self._blend_frequency_separation(
                pri_255,
                sec_255,
                alpha,
                radius=int(parameters.get("SecondaryTextureRadiusSlider", 4)),
                coring_limit=float(
                    parameters.get("SecondaryTextureCoringDecimalSlider", 14.0)
                ),
            )
            mixed = mixed_255 / 255.0
        elif mode == "Identity / Detail":
            mixed = self._mix_identity_detail(p, s, alpha)
        elif mode == "Center weighted":
            mixed = self._mix_center_weighted(p, s, alpha)
        else:
            mixed = torch.lerp(p, s, alpha)
        mixed = mixed.clamp(0.0, 1.0)
        return self._swap_crop_from_unit01(mixed, pri, p_255)

    def _blend_frequency_separation(
        self,
        primary_face: torch.Tensor,
        secondary_face: torch.Tensor,
        alpha: float,
        radius: int = 4,
        coring_limit: float = 16.0,
    ) -> torch.Tensor:
        """Transfer high-frequency texture from secondary onto primary in CIE-LAB.

        Expects CHW faces in 0..255. Returns the same layout/dtype range as
        ``primary_face`` (float 0..255).
        """
        if alpha <= 0.0:
            return primary_face

        device = primary_face.device
        p_f = primary_face.float().clamp(0.0, 255.0) / 255.0
        s_f = secondary_face.float().clamp(0.0, 255.0) / 255.0

        p_lab = kc.rgb_to_lab(p_f.unsqueeze(0))
        s_lab = kc.rgb_to_lab(s_f.unsqueeze(0))

        L_p = p_lab[:, 0:1, :, :]
        L_s = s_lab[:, 0:1, :, :]
        AB_p = p_lab[:, 1:3, :, :]

        r = max(1, int(radius))
        k_size = int(r * 2 + 1)
        sigma_val = float(max(r * 0.5, 0.1))

        L_p_low = v2.functional.gaussian_blur(
            L_p, kernel_size=[k_size, k_size], sigma=[sigma_val, sigma_val]
        )
        L_s_low = v2.functional.gaussian_blur(
            L_s, kernel_size=[k_size, k_size], sigma=[sigma_val, sigma_val]
        )

        L_p_high = L_p - L_p_low
        L_s_high = L_s - L_s_low

        coring_scaled = float(coring_limit) * (100.0 / 255.0)
        L_s_high_cored = coring_scaled * torch.tanh(
            L_s_high / max(coring_scaled, 1e-4)
        )

        low_diff = torch.abs(L_p_low - L_s_low)
        diff_min = 10.0 * (100.0 / 255.0)
        diff_span = 20.0 * (100.0 / 255.0)
        disc_gate = torch.clamp(1.0 - (low_diff - diff_min) / diff_span, 0.0, 1.0)

        sobel_x = self.kernel_sobel_x.to(device)
        sobel_y = self.kernel_sobel_y.to(device)

        gx_p = F.conv2d(L_p_low / 100.0, sobel_x, padding=1)
        gy_p = F.conv2d(L_p_low / 100.0, sobel_y, padding=1)
        grad_p = torch.sqrt(gx_p * gx_p + gy_p * gy_p + 1e-6)

        gx_s = F.conv2d(L_s_low / 100.0, sobel_x, padding=1)
        gy_s = F.conv2d(L_s_low / 100.0, sobel_y, padding=1)
        grad_s = torch.sqrt(gx_s * gx_s + gy_s * gy_s + 1e-6)

        macro_edges = torch.maximum(grad_p, grad_s)
        edge_gate = torch.clamp(1.0 - (macro_edges - 0.10) / 0.20, 0.0, 1.0)

        transfer_mask = disc_gate * edge_gate
        transfer_mask = v2.functional.gaussian_blur(
            transfer_mask, kernel_size=[5, 5], sigma=[1.5, 1.5]
        )

        effective_alpha = float(alpha) * transfer_mask
        L_high_blended = torch.lerp(L_p_high, L_s_high_cored, effective_alpha)
        L_final = torch.clamp(L_p_low + L_high_blended, 0.0, 100.0)

        lab_final = torch.cat([L_final, AB_p], dim=1)
        rgb_final = kc.lab_to_rgb(lab_final).squeeze(0)
        return torch.clamp(rgb_final * 255.0, 0.0, 255.0).contiguous()

    @staticmethod
    def _ensure_swap_crop_chw(tensor: torch.Tensor) -> torch.Tensor:
        """Swap crops are CHW; tolerate a stray HWC buffer."""
        if (
            tensor.dim() == 3
            and tensor.shape[0] not in (1, 3)
            and tensor.shape[-1]
            in (
                1,
                3,
            )
        ):
            return tensor.permute(2, 0, 1).contiguous()
        return tensor

    @staticmethod
    def _swap_crop_to_unit01(tensor: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Return a 0-1 float crop and whether the source was on the 0-255 scale."""
        x = tensor.float()
        was_255 = tensor.dtype == torch.uint8
        if not was_255 and x.numel() > 0:
            was_255 = float(x.max()) > 2.0
        if was_255:
            x = x.div(255.0)
        return x, was_255

    @staticmethod
    def _swap_crop_from_unit01(
        mixed01: torch.Tensor, like: torch.Tensor, was_255: bool
    ) -> torch.Tensor:
        if was_255:
            out = mixed01.mul(255.0)
            if like.dtype == torch.uint8:
                return out.to(torch.uint8).contiguous()
            return out.to(dtype=like.dtype).contiguous()
        return mixed01.to(dtype=like.dtype).contiguous()

    def _mix_identity_detail(
        self, primary01: torch.Tensor, secondary01: torch.Tensor, alpha: float
    ) -> torch.Tensor:
        """Primary low frequencies (identity/shape) + mixed high frequencies (detail)."""
        h = int(primary01.shape[-2])
        k = max(3, (h // 32) * 2 + 1)
        blur = self._get_cached_gaussian_blur(k, k * 0.3)
        low_p = blur(primary01)
        high_p = primary01 - low_p
        high_s = secondary01 - blur(secondary01)
        return low_p + torch.lerp(high_p, high_s, float(alpha))

    @staticmethod
    def _mix_center_weighted(
        primary01: torch.Tensor, secondary01: torch.Tensor, alpha: float
    ) -> torch.Tensor:
        """More secondary in the face interior, more primary at the crop edges."""
        _c, h, w = primary01.shape
        device = primary01.device
        yy = torch.linspace(-1.0, 1.0, h, device=device)
        xx = torch.linspace(-1.0, 1.0, w, device=device)
        grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
        radial = 1.0 - torch.sqrt(grid_x * grid_x + grid_y * grid_y).clamp(0.0, 1.0)
        radial = radial * radial
        weight = (float(alpha) * (0.15 + 0.85 * radial)).clamp(0.0, 1.0)
        return torch.lerp(primary01, secondary01, weight)

    @timed(_secondary_swap_name)
    def _run_secondary_swapper_inference(
        self,
        original_faces: tuple,
        original_face_512: torch.Tensor,
        sec_model: str,
        dfm_model_name,
        valid_s_e,
        valid_t_e,
        parameters: dict,
        debug: bool,
        tform,
        source_latent_cache: dict | None,
        blendswap_source_rgb112: torch.Tensor | None,
        uniface_source_rgb256: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Run the secondary network; return CHW swap or None on failure."""
        sec_parameters, strength_enabled, sec_amount = (
            self._secondary_swapper_runtime_parameters(parameters, sec_model, tform)
        )
        sec_input, sec_dfm, sec_dim, sec_latent = (
            self.get_affined_face_dim_and_swapping_latents(
                original_faces,
                sec_model,
                dfm_model_name,
                valid_s_e,
                valid_t_e,
                sec_parameters,
                debug,
                tform,
                source_latent_out_cache=source_latent_cache,
                blendswap_source_rgb112=blendswap_source_rgb112,
                uniface_source_rgb256=uniface_source_rgb256,
                swapper_autores_track_id=-1,
            )
        )
        if sec_input is None:
            return None
        sec_input = self._apply_face_adj_to_affined(sec_input, sec_dim, parameters)

        sec_itex = ceil(sec_amount / 100.0)
        if sec_itex == 0:
            return original_face_512.clone()

        sec_output_size = int(128 * sec_dim)
        sec_output = torch.zeros(
            (sec_output_size, sec_output_size, 3),
            dtype=torch.float32,
            device=self.models_processor.get_effective_torch_device(),
        )
        sec_input_hwc = sec_input.permute(1, 2, 0).contiguous().div(255.0)
        sec_swap, sec_prev_face = self.get_swapped_and_prev_face(
            sec_output,
            sec_input_hwc,
            original_face_512,
            sec_latent,
            sec_itex,
            sec_dim,
            sec_model,
            sec_dfm,
            sec_parameters,
        )
        if strength_enabled:
            sec_alpha = np.mod(sec_amount, 100) * 0.01
            if sec_alpha == 0:
                sec_alpha = 1.0
            sec_prev_face = (
                torch.mul(sec_prev_face, 255.0).clamp(0, 255).permute(2, 0, 1)
            )
            if sec_prev_face.shape[-1] != sec_swap.shape[-1]:
                sec_prev_face = self._get_cached_resize_bilinear_aa(
                    int(sec_swap.shape[-2]), int(sec_swap.shape[-1])
                )(sec_prev_face)
            sec_swap = (
                torch.lerp(sec_prev_face.float(), sec_swap.float(), float(sec_alpha))
                .to(sec_swap.dtype)
                .contiguous()
            )
        return sec_swap

    def _apply_secondary_swapper_pass(
        self,
        swap: torch.Tensor,
        original_faces: tuple,
        original_face_512: torch.Tensor,
        swapper_model: str,
        dfm_model_name,
        valid_s_e,
        valid_t_e,
        parameters: dict,
        debug: bool,
        debug_info: dict[str, str],
        tform,
        source_latent_cache: dict | None,
        blendswap_source_rgb112: torch.Tensor | None,
        uniface_source_rgb256: torch.Tensor | None,
        native_swap_mask: torch.Tensor | None,
        face_restorer_param_bucket_id: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Mix a secondary swap onto ``swap``. May reuse paused-preview crops."""
        sec_model = str(parameters.get("SecondarySwapModelSelection", "AlphaFace"))
        if not self._secondary_pair_allowed(swapper_model, sec_model, parameters):
            if debug:
                debug_info["Sec_Swapper_Skipped"] = (
                    "Incompatible pair or HyperSwap mix off"
                )
            return swap, native_swap_mask

        blend_alpha = self._secondary_blend_alpha(parameters)
        infer_key = self._secondary_preview_cache_key(parameters, swapper_model)
        cached = self._try_reuse_secondary_preview_cache(
            infer_key=infer_key, face_bucket_id=face_restorer_param_bucket_id
        )
        cached_sec = cached.get("secondary") if cached else None

        if blend_alpha <= 0.0:
            self._store_secondary_preview_cache(
                infer_key=infer_key,
                face_bucket_id=face_restorer_param_bucket_id,
                primary=swap,
                secondary=cached_sec if isinstance(cached_sec, torch.Tensor) else None,
                native_mask=native_swap_mask,
            )
            return swap, native_swap_mask

        sec_swap: torch.Tensor | None = None
        if isinstance(cached_sec, torch.Tensor):
            sec_swap = cached_sec.to(
                device=self.models_processor.get_effective_torch_device(),
                non_blocking=False,
            )
        else:
            sec_swap = self._run_secondary_swapper_inference(
                original_faces,
                original_face_512,
                sec_model,
                dfm_model_name,
                valid_s_e,
                valid_t_e,
                parameters,
                debug,
                tform,
                source_latent_cache,
                blendswap_source_rgb112,
                uniface_source_rgb256,
            )
        if sec_swap is None:
            return swap, native_swap_mask

        mixed = self._mix_secondary_swap_tensors(swap, sec_swap, parameters)
        self._store_secondary_preview_cache(
            infer_key=infer_key,
            face_bucket_id=face_restorer_param_bucket_id,
            primary=swap,
            secondary=sec_swap,
            native_mask=native_swap_mask,
        )
        return mixed, native_swap_mask

    def _annotate_yawnet_degrees(
        self,
        img: torch.Tensor,
        faces: list,
        control: dict,
    ) -> None:
        """Store a full-circle YawNet angle on each face, in the working frame."""
        if not faces:
            return
        if not control.get("LandmarkDetectToggle", True):
            return
        if not control.get("YawNetEnableToggle", False):
            return
        try:
            min_kappa = float(control.get("YawNetMinKappaDecimalSlider", 0.0) or 0.0)
        except (TypeError, ValueError):
            min_kappa = 0.0
        head_bboxes = self.models_processor.run_detect_head_bboxes(img)
        estimator = self.models_processor.face_landmark_detectors
        for fface in faces:
            bbox = fface.get("bbox")
            if bbox is None:
                continue
            result = estimator.estimate_head_yaw_yawnet(
                img, bbox, head_bboxes, min_kappa=min_kappa
            )
            if result is not None:
                fface["yawnet_deg"] = result[0]

    def _recover_from_swap_oom(self, exc: Exception) -> None:
        """Free cached VRAM and warn the user when a swap failed for lack of it.

        The face is left unswapped by the caller. Any other error is ignored here.
        """
        err_text = str(exc).lower()
        if not isinstance(exc, torch.cuda.OutOfMemoryError) and not any(
            token in err_text
            for token in (
                "out of memory",
                "cudamalloc",
                "failed to allocate memory",
                "bfc_arena",
            )
        ):
            return
        try:
            self.models_processor.request_ort_arena_shrink()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"[WARN] Could not reclaim VRAM after an out-of-memory error: {e}")

        # Shared by all workers: one toast every 10 s, not one per failed frame.
        now = time.monotonic()
        last_warn = getattr(self.main_window, "_last_cuda_oom_toast_ts", None)
        if last_warn is not None and now - last_warn < 10.0:
            return
        self.main_window._last_cuda_oom_toast_ts = now
        self.main_window.display_toast_signal.emit(
            "Out of VRAM",
            "Not enough VRAM to swap a face, so the original face is shown. "
            "Try fewer threads or lighter models.",
            "warning",
        )

    @timed("Face Alignment")
    def swap_core(
        self,
        img: torch.Tensor,
        kps_5: np.ndarray,
        kps: np.ndarray | None = None,  # FW-ROBUST-06: changed default False -> None
        kps_203: np.ndarray | None = None,  # NEW: Dedicated 203 points
        s_e: np.ndarray | None = None,
        t_e: np.ndarray | None = None,
        parameters: dict | None = None,
        control: dict | None = None,
        dfm_model_name: str | None = None,
        is_perspective_crop: bool = False,
        kv_map: Dict | None = None,
        yawnet_deg: float | None = None,
        source_latent_cache: dict | None = None,
        alignment_img: torch.Tensor | None = None,
        prefetched_swap_chw_uint8: torch.Tensor | None = None,
        prefetched_prev_face_hwc: torch.Tensor | None = None,
        prefetched_native_mask: torch.Tensor | None = None,
        blendswap_source_rgb112: torch.Tensor | None = None,
        uniface_source_rgb256: torch.Tensor | None = None,
        swapper_autores_track_id: int = -1,
        gather_pre_primary_restorer_tails: list | None = None,
        face_restorer_param_bucket_id: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """
        Core function for face swapping. Handles:
        1. Alignment and Scaling.
        2. Swapping (Model inference).
        3. Blending and Masking (XSeg, Occluder, Texture Transfer).
        4. Color Correction.
        5. Restoration (GFPGAN/CodeFormer).
        6. Reverse alignment (Untransform).
        """
        valid_s_e = s_e if isinstance(s_e, np.ndarray) else None
        valid_t_e = t_e if isinstance(t_e, np.ndarray) else None
        parameters = parameters if parameters is not None else {}
        control = control if control is not None else {}
        # Multi-GPU routing (incl. CPU logical slot): keep all swap inputs on the same
        # device as ORT/torch for this thread — latent cache may come from another worker.
        _swap_dev = torch.device(self.models_processor.get_effective_torch_device())
        if img.device != _swap_dev:
            img = img.to(_swap_dev, non_blocking=False)
        if alignment_img is not None and alignment_img.device != _swap_dev:
            alignment_img = alignment_img.to(_swap_dev, non_blocking=False)
        if (
            prefetched_swap_chw_uint8 is not None
            and prefetched_swap_chw_uint8.device != _swap_dev
        ):
            prefetched_swap_chw_uint8 = prefetched_swap_chw_uint8.to(
                _swap_dev, non_blocking=False
            )
        if (
            prefetched_prev_face_hwc is not None
            and prefetched_prev_face_hwc.device != _swap_dev
        ):
            prefetched_prev_face_hwc = prefetched_prev_face_hwc.to(
                _swap_dev, non_blocking=False
            )
        if (
            prefetched_native_mask is not None
            and prefetched_native_mask.device != _swap_dev
        ):
            prefetched_native_mask = prefetched_native_mask.to(
                _swap_dev, non_blocking=False
            )
        if (
            blendswap_source_rgb112 is not None
            and blendswap_source_rgb112.device != _swap_dev
        ):
            blendswap_source_rgb112 = blendswap_source_rgb112.to(
                _swap_dev, non_blocking=False
            )
        if (
            uniface_source_rgb256 is not None
            and uniface_source_rgb256.device != _swap_dev
        ):
            uniface_source_rgb256 = uniface_source_rgb256.to(
                _swap_dev, non_blocking=False
            )
        swapper_model = parameters["SwapModelSelection"]
        itex = 1  # FW-BUG-10: default before any branching to prevent NameError
        _swap_core_perf: _PerfStageCollector | None = None
        _do_swap_prof = _pipeline_profile_collect_enabled(
            self.main_window
        ) or _env_flag("VISIOMASTER_PERF_SWAP_CORE")
        if _do_swap_prof:
            _cuda_sc = (
                self.models_processor.device == "cuda" and torch.cuda.is_available()
            )
            _sync_sc = _pipeline_profile_cuda_sync(self.main_window)
            if not _pipeline_profile_collect_enabled(self.main_window):
                _sync_sc = _cuda_sc
            _swap_core_perf = _PerfStageCollector(_sync_sc)

        # FW-PERF-4: set_scaling_transforms is already called in process_frame;
        # calling it again here per-face-per-frame rebuilds 12 transform objects
        # unnecessarily. Removed.

        debug = control.get("CommandLineDebugEnableToggle", False)
        debug_info: dict[str, str] = {}

        tform = self.get_face_similarity_tform(swapper_model, kps_5)

        # OPTIMIZATION: Transform full-frame smoothed keypoints to the 512x512 crop space
        kps_all_crop = None
        if kps_203 is not None and len(kps_203) == 203:
            raw_kps_crop = tform(kps_203)
            kps_all_crop = np.array(raw_kps_crop, dtype=np.float32)
        elif kps is not None:
            _kps_full = np.asarray(kps, dtype=np.float32)
            if _kps_full.shape[0] >= 203:
                raw_kps_crop = tform(_kps_full[:203])
                kps_all_crop = np.array(raw_kps_crop, dtype=np.float32)

        # DMDNet: 68 pts in swap-crop space (from 106-pt target landmarks when available).
        dmd_lm68_crop: np.ndarray | None = None
        if kps is not None:
            try:
                kp = np.asarray(kps, dtype=np.float32)
                if kp.ndim == 3:
                    kp = kp.reshape(-1, kp.shape[-1])
                nk = int(kp.shape[0])
                if nk >= 106:
                    from app.processors.dmdnet_landmarks import landmarks106_to_68_xy

                    lm68_img = landmarks106_to_68_xy(kp)
                    dmd_lm68_crop = np.asarray(tform(lm68_img), dtype=np.float32)
                elif nk >= 68:
                    dmd_lm68_crop = np.asarray(
                        tform(kp[:68, :2].astype(np.float64)), dtype=np.float32
                    )
            except Exception as _e:
                if debug:
                    print(f"[DEBUG] DMDNet landmark build failed: {_e}")

        # FW-PERF-5: use promoted instance-attribute transforms (initialized in
        # set_scaling_transforms) instead of constructing new objects each call
        t512_mask = self.t512_mask
        t128_mask = self.t128_mask
        assert t512_mask is not None, (
            "t512_mask must be initialized via set_scaling_transforms before swap_core"
        )
        assert t128_mask is not None, (
            "t128_mask must be initialized via set_scaling_transforms before swap_core"
        )

        _face_interp = (
            "bicubic"
            if parameters.get("FaceAlignmentInterpolation", "Bilinear") == "Bicubic"
            else "bilinear"
        )
        _only_256 = self._alignment_only_256(swapper_model, parameters)
        _img_align = img if alignment_img is None else alignment_img
        alphaface_scale_val = 1.0
        original_face_512, original_face_384, original_face_256, original_face_128 = (
            self.get_transformed_and_scaled_faces(
                tform, _img_align, interp_mode=_face_interp, only_256=_only_256
            )
        )
        (
            original_face_512,
            original_face_384,
            original_face_256,
            original_face_128,
        ), _pre_swap_shaped = self._shape_original_faces_before_swap(
            (
                original_face_512,
                original_face_384,
                original_face_256,
                original_face_128,
            ),
            tform,
            kps_5,
            parameters,
            _only_256,
        )
        if _pre_swap_shaped:
            # Landmarks projected from the unshaped frame no longer match the crop.
            kps_all_crop = None
        _hair_face = None
        if (
            self._hair_frame is not None
            and not is_perspective_crop
            and parameters.get("HairMattingTemporalSmoothToggle", False)
        ):
            # Parsed here instead of at the blend: the next frame waits for it.
            _hair_face = self.models_processor.face_mattings.publish_hair_mask(
                self.video_processor.hair_mask_smoother,
                self._hair_frame,
                original_face_512,
                parameters,
                kps_5,
                swapper_autores_track_id,
            )
        original_faces = (
            original_face_512,
            original_face_384,
            original_face_256,
            original_face_128,
        )
        swap = original_face_512
        # Initialise prev_face to the normalised original face so that the
        # StrengthEnableToggle blend at the end of swap_core always has a valid
        # tensor, even when get_swapped_and_prev_face is skipped (e.g. DFM
        # selected but no model file chosen, or input_face_affined is None).
        prev_face = torch.div(original_face_512.float(), 255.0).permute(1, 2, 0)

        if _swap_core_perf is not None:
            _swap_core_perf.mark("sc_align_crop")

        dfm_model_instance = None

        # HyperSwap predicts its own validity mask; it is folded into swap_mask right
        # before the paste so nothing downstream can overwrite it.
        native_mask_strength = self._hyperswap_native_mask_strength(
            swapper_model, parameters
        )
        native_swap_mask: torch.Tensor | None = (
            prefetched_native_mask if native_mask_strength > 0.0 else None
        )

        _preview_cache = None
        if (
            self.is_single_frame
            and self._secondary_swapper_requested(parameters)
            and prefetched_swap_chw_uint8 is None
        ):
            _preview_cache = self._try_reuse_secondary_preview_cache(
                infer_key=self._secondary_preview_cache_key(parameters, swapper_model),
                face_bucket_id=face_restorer_param_bucket_id,
            )

        # --- SWAPPING INFERENCE ---
        phase(f"Swap ({swapper_model})")
        _ran_primary_swap = False
        _skipped_primary_from_cache = False
        if isinstance(_preview_cache, dict) and isinstance(
            _preview_cache.get("primary"), torch.Tensor
        ):
            _dev = self.models_processor.get_effective_torch_device()
            swap = _preview_cache["primary"].to(device=_dev, non_blocking=False)
            _nm = _preview_cache.get("native_mask")
            if isinstance(_nm, torch.Tensor):
                native_swap_mask = _nm.to(device=_dev, non_blocking=False)
            _ran_primary_swap = True
            _skipped_primary_from_cache = True
        elif prefetched_swap_chw_uint8 is not None:
            swap = prefetched_swap_chw_uint8
            if swap.dtype != torch.uint8:
                swap = torch.clamp(swap, 0, 255).to(torch.uint8)
            _ps = swap.shape
            if len(_ps) != 3 or _ps[1] != _ps[2] or _ps[1] % 128 != 0:
                raise ValueError(
                    "prefetched_swap_chw_uint8 must be CHW with square side multiple of 128"
                )
            dim = _ps[1] // 128
            itex = 1
            # Fractional Strength lerp needs the pre-swap crop (same as get_swapped_and_prev_face).
            if prefetched_prev_face_hwc is not None:
                prev_face = prefetched_prev_face_hwc
            else:
                prev_face = torch.div(swap.float(), 255.0).permute(1, 2, 0)
            _ran_primary_swap = True
        elif valid_s_e is not None or (
            swapper_model == "DeepFaceLive (DFM)" and dfm_model_name
        ):
            _sl_cached: torch.Tensor | None = None
            if (
                source_latent_cache is not None
                and valid_s_e is not None
                and swapper_model != "DeepFaceLive (DFM)"
            ):
                _m = str(swapper_model)
                _sl_cached = source_latent_cache.get((id(valid_s_e), _m))
                if _sl_cached is None:
                    try:
                        _sl_cached = source_latent_cache.get(
                            ("h", hash(valid_s_e.tobytes()), _m)
                        )
                    except Exception:
                        pass
            input_face_affined, dfm_model_instance, dim, latent = (
                self.get_affined_face_dim_and_swapping_latents(
                    original_faces,
                    swapper_model,
                    dfm_model_name,
                    valid_s_e,
                    valid_t_e,
                    parameters,
                    debug,
                    tform,
                    cached_source_latent_torch=_sl_cached,
                    source_latent_out_cache=source_latent_cache,
                    blendswap_source_rgb112=blendswap_source_rgb112,
                    uniface_source_rgb256=uniface_source_rgb256,
                    swapper_autores_track_id=int(swapper_autores_track_id),
                )
            )

            # FW-BUG-03: guard input_face_affined is None (latent computation failed)
            if input_face_affined is None:
                swap = original_face_512
                # skip to mask section — latent computation failed, use original face
            else:
                # Optional Face Scaling adjustment
                if swapper_model == "AlphaFace":
                    if parameters.get("FaceAdjEnableToggle", False):
                        try:
                            scale_val = (
                                1.0
                                + float(parameters.get("FaceScaleAmountSlider", 0))
                                / 100.0
                            )
                        except (TypeError, ValueError):
                            scale_val = 1.0
                        if scale_val != 1.0:
                            alphaface_scale_val = scale_val
                else:
                    input_face_affined = self._apply_face_adj_to_affined(
                        input_face_affined, dim, parameters
                    )

                itex = 1
                if parameters["StrengthEnableToggle"]:
                    itex = ceil(parameters["StrengthAmountSlider"] / 100.0)

                output_size = int(128 * dim)
                output = torch.zeros(
                    (output_size, output_size, 3),
                    dtype=torch.float32,
                    device=self.models_processor.get_effective_torch_device(),
                )
                input_face_affined = input_face_affined.permute(1, 2, 0).contiguous()
                input_face_affined = torch.div(input_face_affined, 255.0)

                if native_mask_strength > 0.0:
                    native_swap_mask = torch.empty(
                        (1, 1, output_size, output_size),
                        dtype=torch.float32,
                        device=self.models_processor.get_effective_torch_device(),
                    ).contiguous()

                swap, prev_face = self.get_swapped_and_prev_face(
                    output,
                    input_face_affined,
                    original_face_512,
                    latent,
                    itex,
                    dim,
                    swapper_model,
                    dfm_model_instance,
                    parameters,
                    native_mask_out=native_swap_mask,
                )
                _ran_primary_swap = True
                # The run falls back to a mask-less bind if the export/engine rejects it.
                if not self.models_processor.hyperswap_native_mask_ready():
                    native_swap_mask = None

        else:
            swap = original_face_512
            if parameters["StrengthEnableToggle"]:
                itex = ceil(parameters["StrengthAmountSlider"] / 100.0)
                prev_face = torch.div(swap, 255.0)
                prev_face = prev_face.permute(1, 2, 0)

        if parameters["StrengthEnableToggle"] and not _skipped_primary_from_cache:
            if itex == 0:
                swap = original_face_512.clone()
            else:
                alpha = np.mod(parameters["StrengthAmountSlider"], 100) * 0.01
                if alpha == 0:
                    alpha = 1

                prev_face = torch.mul(prev_face, 255)
                prev_face = torch.clamp(prev_face, 0, 255)
                prev_face = prev_face.permute(2, 0, 1)

                if prev_face.shape[-1] != swap.shape[-1]:
                    prev_face = self._get_cached_resize_bilinear_aa(
                        swap.shape[-2], swap.shape[-1]
                    )(prev_face)

                swap = (
                    torch.lerp(prev_face.float(), swap.float(), alpha)
                    .to(swap.dtype)
                    .contiguous()
                )

        if _swap_core_perf is not None:
            _swap_core_perf.mark("sc_swap_strength")

        if self._secondary_swapper_requested(parameters):
            if _ran_primary_swap:
                swap, native_swap_mask = self._apply_secondary_swapper_pass(
                    swap,
                    original_faces,
                    original_face_512,
                    swapper_model,
                    dfm_model_name,
                    valid_s_e,
                    valid_t_e,
                    parameters,
                    debug,
                    debug_info,
                    tform,
                    source_latent_cache,
                    blendswap_source_rgb112,
                    uniface_source_rgb256,
                    native_swap_mask,
                    face_restorer_param_bucket_id,
                )
            if _swap_core_perf is not None:
                _swap_core_perf.mark("sc_secondary_swap")

        # --- DYNAMIC MASKS INITIALIZATION ---
        phase("Masks and Blending")
        current_swap_h, current_swap_w = swap.shape[1], swap.shape[2]

        yaw_deg, pitch_deg = faceutil.calc_face_yaw_pitch(kps_5)
        # Profile safeguard only. yaw_deg itself still feeds the side mask, whose
        # slider is calibrated in 5-landmark pseudo-degrees.
        if yawnet_deg is not None:
            guard_yaw_deg = (
                self.models_processor.face_landmark_detectors.yaw_from_frontal(
                    yawnet_deg
                )
            )
        else:
            guard_yaw_deg = abs(float(yaw_deg))
        if parameters.get("ProfileAngleMaskEnableToggle", False):
            _sm_key = (
                round(float(yaw_deg), 2),
                round(float(pitch_deg), 2),
                int(current_swap_h),
                int(current_swap_w),
                round(float(tform.scale), 3),
                int(parameters.get("ProfileAngleMaskThresholdSlider", 20)),
                round(float(parameters.get("ProfileAngleMaskStrengthSlider", 100)), 1),
            )
            _sm_hit = self._dynamic_side_mask_cache.get(_sm_key)
            if _sm_hit is not None:
                side_mask = _sm_hit
            else:
                side_mask = self.get_dynamic_side_mask(
                    yaw_deg,
                    pitch_deg,
                    current_swap_h,
                    current_swap_w,
                    self.models_processor.get_effective_torch_device(),
                    parameters,
                    kps_5,
                    tform,
                )
                self._dynamic_side_mask_cache[_sm_key] = side_mask
        else:
            side_mask = self.get_dynamic_side_mask(
                yaw_deg,
                pitch_deg,
                current_swap_h,
                current_swap_w,
                self.models_processor.get_effective_torch_device(),
                parameters,
                kps_5,
                tform,
            )

        # FW-PERF-09: skip get_border_mask entirely when the toggle is off;
        # when disabled it would just return all-ones, so the result equals side_mask.
        if parameters.get("BordermaskEnableToggle", False):
            border_mask = self.get_border_mask(parameters)
            if (
                border_mask.shape[1] != current_swap_h
                or border_mask.shape[2] != current_swap_w
            ):
                resizer = self._get_cached_resize_bilinear_aa(
                    current_swap_h, current_swap_w
                )
                border_mask = resizer(border_mask)
            border_mask = border_mask * side_mask
        else:
            border_mask = side_mask

        swap_mask = torch.ones(
            (current_swap_h, current_swap_w),
            dtype=torch.float32,
            device=self.models_processor.get_effective_torch_device(),
        )
        swap_mask = torch.unsqueeze(swap_mask, 0)
        swap_mask_noFP = border_mask.clone()

        # FW-MEM-03: allocate one base ones-tensor and share it for masks that will
        # be unconditionally overwritten before first read; only deep-clone where the
        # initial all-ones value is truly consumed before the mask is reassigned.
        BgExclude = torch.ones(
            (1, 512, 512),
            dtype=torch.float32,
            device=self.models_processor.get_effective_torch_device(),
        )
        diff_mask = BgExclude
        texture_mask_view = BgExclude
        texture_exclude_512 = BgExclude
        calc_mask = BgExclude
        calc_mask_dill = BgExclude
        mask_forcalc_512 = BgExclude

        M_ref = cast(np.ndarray, tform.params)[0:2]
        ones_column_ref = np.ones((kps_5.shape[0], 1), dtype=np.float32)
        kps_ref = np.hstack([kps_5, ones_column_ref]) @ M_ref.T
        blend_dst = self._restorer_blend_template(tform, swapper_model, parameters)

        swap = torch.clamp(swap, 0.0, 255.0)
        # Custom batched Inswapper uses empty_like(batch_input); if the affine path
        # ever yields FP16, torchvision GaussianBlur + CPU conv sharpness hit
        # "mixed dtype (CPU): expect parameter to have scalar type of Float".
        swap = swap.float()

        if _swap_core_perf is not None:
            _swap_core_perf.mark("sc_border_mask_init")

        # --- FACE EDITING (Beginning) ---
        # Expression Restorer beginning
        if (
            parameters["FaceExpressionEnableBothToggle"]
            and (
                parameters["FaceExpressionLipsToggle"]
                or parameters["FaceExpressionEyesToggle"]
                or parameters["FaceExpressionBrowsToggle"]
                or parameters["FaceExpressionGeneralToggle"]
                or parameters.get("FaceExpressionModeSelection", "Advanced") == "Simple"
                or parameters.get("FaceExpressionModeSelection", "Advanced") == "Recast"
            )
            and parameters["FaceExpressionBeforeTypeSelection"] == "Beginning"
        ):
            if parameters.get("FaceExpressionModeSelection", "Advanced") == "Recast":
                swap = self.frame_edits.apply_perform_recast(
                    original_face_512,
                    swap,
                    cast(dict, parameters),
                    driving_kps=kps_all_crop,
                    control=control,
                )
            else:
                swap = self.frame_edits.apply_face_expression_restorer(
                    original_face_512,
                    swap,
                    cast(dict, parameters),
                    driving_kps=kps_all_crop,
                    control=control,
                )

        # Face editor beginning
        if (
            parameters["FaceEditorEnableToggle"]
            and self.local_control_state_from_feeder.get(
                "edit_enabled", True
            )  # FW-RACE-02
            and parameters["FaceEditorBeforeTypeSelection"] == "Beginning"
        ):
            editor_mask = swap_mask.clone()
            swap = (
                torch.lerp(original_face_512.float(), swap.float(), editor_mask)
                .to(swap.dtype)
                .contiguous()
            )
            swap = self.frame_edits.swap_edit_face_core(
                swap,
                swap,
                parameters,
                control,
            )

        swap = self._apply_face_shaping_if_enabled(
            swap, kps_ref, parameters, "Beginning", pre_swap_applied=_pre_swap_shaped
        )

        # First Denoiser pass - Before Restorers
        if control.get("DenoiserUNetEnableBeforeRestorersToggle", False):
            swap = self._apply_denoiser_pass(swap, control, "Before", kv_map)

        # --- MOUTH ENHANCEMENT & ALIGNMENT (PRE-RESTORER) ---
        paste_after_restorer = parameters.get("MouthParserStretchAfterToggle", False)

        if not paste_after_restorer:
            mouth_overlay_pkg = None
            if hasattr(self.models_processor, "face_masks"):
                mouth_overlay_pkg = self.models_processor.face_masks.get_mouth_overlay(
                    swap, original_face_512, parameters
                )

            if mouth_overlay_pkg is not None:
                overlay_rgb, overlay_mask = mouth_overlay_pkg
                if overlay_rgb is not None and overlay_mask is not None:
                    if overlay_rgb.shape[-1] != swap.shape[-1]:
                        _r_ov = self._get_cached_resize_bilinear_aa(
                            swap.shape[-2], swap.shape[-1]
                        )
                        overlay_rgb = _r_ov(overlay_rgb)
                        overlay_mask = _r_ov(overlay_mask.unsqueeze(0)).squeeze(0)

                    swap = swap * (1.0 - overlay_mask) + overlay_rgb * overlay_mask

        # FW-PERF-12: same predicate as the mask/parser block below — computed early so
        # we can skip a full 512² clone when nothing downstream needs a separate buffer.
        need_any_parser = (
            parameters.get("FaceParserEnableToggle", False)
            or (
                parameters.get("DFLXSegEnableToggle", False)
                and (
                    (
                        parameters.get("XSegMouthEnableToggle", False)
                        and parameters.get("DFLXSegSizeSlider", 0)
                        != parameters.get("DFLXSeg2SizeSlider", 0)
                    )
                    or parameters.get("XSegExcludeInnerMouthToggle", False)
                )
            )
            or (
                (
                    parameters.get("TransferTextureEnableToggle", False)
                    or parameters.get("DifferencingEnableToggle", False)
                )
                and (parameters.get("ExcludeMaskEnableToggle", False))
            )
        )
        _swap_restore_needs_clone = (
            parameters.get("OccluderEnableToggle", False)
            or need_any_parser
            or parameters.get("PortraitMattingRVMEnableToggle", False)
            or parameters.get("U2NetSalientMaskEnableToggle", False)
            or (
                parameters.get("FaceEditorEnableToggle", False)
                and self.local_control_state_from_feeder.get("edit_enabled", True)
                and parameters.get("FaceEditorBeforeTypeSelection", "")
                == "After First Restorer"
            )
        )

        # Denoiser / expression / editor may yield FP16; restorers + sharpness auto
        # need float32 for CPU-side convs (see swap.float() note above).
        swap = swap.float()

        if _swap_core_perf is not None:
            _swap_core_perf.mark("sc_swap_after_border_fx")

        # --- RESTORATION 1 ---
        # FW-PERF-11: defer clone until we know it is needed (lazy snapshot)
        swap_original = None

        @timed("Masks and Blending")
        def _swap_core_after_primary_restorer(
            swap_restorecalc_in: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
            nonlocal \
                swap, \
                swap_mask, \
                swap_mask_noFP, \
                debug_info, \
                texture_exclude_512, \
                diff_mask, \
                texture_mask_view, \
                calc_mask, \
                calc_mask_dill, \
                mask_forcalc_512, \
                border_mask
            swap_restorecalc = swap_restorecalc_in
            # Occluder
            if parameters["OccluderEnableToggle"]:
                mask = self.models_processor.face_masks.apply_occlusion(
                    original_face_256,
                    parameters["OccluderSizeSlider"],
                    parameters=parameters,
                    original_face_512=swap_restorecalc,
                    yaw_deg=guard_yaw_deg,
                )
                if mask.shape[-1] != swap_mask.shape[-1]:
                    mask = self._get_cached_resize_bilinear_aa(
                        swap_mask.shape[-2], swap_mask.shape[-1]
                    )(mask)
                swap_mask.mul_(mask)

                _occ_blur = parameters["OccluderXSegBlurSlider"]
                gauss = self._get_cached_gaussian_blur(
                    _occ_blur * 2 + 1, (_occ_blur + 1) * 0.2
                )
                swap_mask = gauss(swap_mask)

                if swap_mask_noFP.shape[-1] != swap_mask.shape[-1]:
                    swap_mask_noFP = self._get_cached_resize_bilinear_aa(
                        swap_mask.shape[-2], swap_mask.shape[-1]
                    )(swap_mask_noFP)
                swap_mask_noFP *= swap_mask

            if parameters.get("PortraitMattingRVMEnableToggle", False):
                alpha = self.models_processor.face_masks.run_rvm_portrait_alpha(
                    swap_restorecalc
                )
                if alpha.shape[-1] != swap_mask.shape[-1]:
                    alpha = self._get_cached_resize_bilinear_aa(
                        swap_mask.shape[-2], swap_mask.shape[-1]
                    )(alpha.unsqueeze(0)).squeeze(0)
                swap_mask = swap_mask * alpha
                if swap_mask_noFP.shape[-1] != swap_mask.shape[-1]:
                    swap_mask_noFP = self._get_cached_resize_bilinear_aa(
                        swap_mask.shape[-2], swap_mask.shape[-1]
                    )(swap_mask_noFP)
                swap_mask_noFP *= swap_mask

            if parameters.get("U2NetSalientMaskEnableToggle", False):
                sal = self.models_processor.face_masks.run_u2netp_salient_alpha(
                    swap_restorecalc
                )
                if sal.shape[-1] != swap_mask.shape[-1]:
                    sal = self._get_cached_resize_bilinear_aa(
                        swap_mask.shape[-2], swap_mask.shape[-1]
                    )(sal.unsqueeze(0)).squeeze(0)
                swap_mask = swap_mask * sal
                if swap_mask_noFP.shape[-1] != swap_mask.shape[-1]:
                    swap_mask_noFP = self._get_cached_resize_bilinear_aa(
                        swap_mask.shape[-2], swap_mask.shape[-1]
                    )(swap_mask_noFP)
                swap_mask_noFP.mul_(swap_mask)

            if _swap_core_perf is not None:
                _swap_core_perf.mark("sc_occluder_matting")

            # --- MASKS (Parser / CLIPs / Restore) ---
            # need_any_parser computed above (FW-PERF-12)

            FaceParser_mask = None
            mouth_512 = None
            inner_mouth_protection_512 = None

            if need_any_parser:
                out = self.models_processor.process_masks_and_masks(
                    swap_restorecalc,
                    original_face_512,
                    parameters,
                    control,
                )
                if not parameters.get("FaceParserEndToggle", False):
                    FaceParser_mask = out.get("FaceParser_mask", None)

                texture_exclude_512 = out.get("texture_mask", texture_exclude_512)
                mouth_512 = out.get("mouth", None)
                inner_mouth_protection_512 = out.get("inner_mouth_protection", None)

            if FaceParser_mask is not None:
                if FaceParser_mask.shape[-1] != swap_mask.shape[-1]:
                    FaceParser_mask = self._get_cached_resize_bilinear_aa(
                        swap_mask.shape[-2], swap_mask.shape[-1]
                    )(FaceParser_mask)
                swap_mask.mul_(FaceParser_mask)

            # CLIPs
            if parameters.get("ClipEnableToggle", False):
                mask_clip = self.models_processor.run_CLIPs(
                    original_face_512,
                    parameters["ClipText"],
                    parameters["ClipAmountSlider"],
                )
                if mask_clip.shape[-1] != swap_mask.shape[-1]:
                    mask_clip = self._get_cached_resize_bilinear_aa(
                        swap_mask.shape[-2], swap_mask.shape[-1]
                    )(mask_clip)
                swap_mask.mul_(mask_clip)
                if swap_mask_noFP.shape[-1] != mask_clip.shape[-1]:
                    swap_mask_noFP = self._get_cached_resize_bilinear_aa(
                        mask_clip.shape[-2], mask_clip.shape[-1]
                    )(swap_mask_noFP)
                swap_mask_noFP.mul_(mask_clip)

            # Restore Eyes/Mouth + blink-only eye mask (no full Restore Eyes)
            _restore_mouth_on = parameters.get("RestoreMouthEnableToggle", False)
            _restore_eyes_on = parameters.get("RestoreEyesEnableToggle", False)
            _blink_eye_mask_on = parameters.get("BlinkAwareEyeMaskEnableToggle", False)
            if _restore_mouth_on or _restore_eyes_on or _blink_eye_mask_on:
                M = cast(np.ndarray, tform.params)[0:2]
                ones_column = np.ones((kps_5.shape[0], 1), dtype=np.float32)
                dst_kps_5 = np.hstack([kps_5, ones_column]) @ M.T

                img_swap_mask = torch.ones(
                    (1, 512, 512),
                    dtype=torch.float32,
                    device=self.models_processor.get_effective_torch_device(),
                )
                img_orig_mask = torch.zeros(
                    (1, 512, 512),
                    dtype=torch.float32,
                    device=self.models_processor.get_effective_torch_device(),
                )

                if _restore_mouth_on:
                    img_swap_mask = self.models_processor.restore_mouth(
                        img_orig_mask,
                        img_swap_mask,
                        dst_kps_5,
                        parameters["RestoreMouthBlendAmountSlider"] / 100.0,
                        parameters["RestoreMouthFeatherBlendSlider"],
                        parameters["RestoreMouthSizeFactorSlider"] / 100.0,
                        parameters["RestoreXMouthRadiusFactorDecimalSlider"],
                        parameters["RestoreYMouthRadiusFactorDecimalSlider"],
                        parameters["RestoreXMouthOffsetSlider"],
                        parameters["RestoreYMouthOffsetSlider"],
                    ).clamp(0, 1)

                if _restore_eyes_on:
                    _base_eye_blend = parameters["RestoreEyesBlendAmountSlider"] / 100.0
                    _eye_blend = self._effective_restore_eyes_blend_alpha(
                        _base_eye_blend,
                        parameters,
                        kps_all_crop,
                        swapper_autores_track_id,
                        original_face_512,
                        dst_kps_5,
                    )
                    img_swap_mask = self.models_processor.restore_eyes(
                        img_orig_mask,
                        img_swap_mask,
                        dst_kps_5,
                        _eye_blend,
                        parameters["RestoreEyesFeatherBlendSlider"],
                        parameters["RestoreEyesSizeFactorDecimalSlider"],
                        parameters["RestoreXEyesRadiusFactorDecimalSlider"],
                        parameters["RestoreYEyesRadiusFactorDecimalSlider"],
                        parameters["RestoreXEyesOffsetSlider"],
                        parameters["RestoreYEyesOffsetSlider"],
                        parameters["RestoreEyesSpacingOffsetSlider"],
                    ).clamp(0, 1)
                elif _blink_eye_mask_on:
                    _base_blink = (
                        float(parameters.get("BlinkAwareEyeMaskBlendSlider", 52))
                        / 100.0
                    )
                    _eye_blend = self._effective_restore_eyes_blend_alpha(
                        _base_blink,
                        parameters,
                        kps_all_crop,
                        swapper_autores_track_id,
                        original_face_512,
                        dst_kps_5,
                    )
                    img_swap_mask = self.models_processor.restore_eyes(
                        img_orig_mask,
                        img_swap_mask,
                        dst_kps_5,
                        _eye_blend,
                        parameters["RestoreEyesFeatherBlendSlider"],
                        parameters["RestoreEyesSizeFactorDecimalSlider"],
                        parameters["RestoreXEyesRadiusFactorDecimalSlider"],
                        parameters["RestoreYEyesRadiusFactorDecimalSlider"],
                        parameters["RestoreXEyesOffsetSlider"],
                        parameters["RestoreYEyesOffsetSlider"],
                        parameters["RestoreEyesSpacingOffsetSlider"],
                    ).clamp(0, 1)

                if parameters.get("RestoreEyesMouthBlurSlider", 0) > 0:
                    b = parameters["RestoreEyesMouthBlurSlider"]
                    img_swap_mask = self._get_cached_gaussian_blur(
                        b * 2 + 1, (b + 1) * 0.2
                    )(img_swap_mask)

                if img_swap_mask.shape[-1] != swap_mask.shape[-1]:
                    mask_resized = self._get_cached_resize_bilinear_aa(
                        swap_mask.shape[-2], swap_mask.shape[-1]
                    )(img_swap_mask)
                else:
                    mask_resized = img_swap_mask
                swap_mask = swap_mask * mask_resized

            if _swap_core_perf is not None:
                _swap_core_perf.mark("sc_parser_clip_restore_mouth")

            # --- DFL XSeg ---
            # FW-PERF-5: use promoted instance-attribute transform
            t256_near = self.t256_near
            assert t256_near is not None, (
                "t256_near must be initialized via set_scaling_transforms"
            )

            if parameters.get("DFLXSegEnableToggle", False):
                img_xseg_256 = t256_near(original_face_512)
                mouth_256 = None
                inner_mouth_protection_256 = None
                if (
                    parameters.get("DFLXSegEnableToggle", False)
                    and parameters.get("XSegMouthEnableToggle", False)
                    and parameters.get("DFLXSegSizeSlider", 0)
                    != parameters.get("DFLXSeg2SizeSlider", 0)
                    and mouth_512 is not None
                ):
                    mouth_256 = t256_near(mouth_512.unsqueeze(0))

                if (
                    parameters.get("XSegExcludeInnerMouthToggle", False)
                    and inner_mouth_protection_512 is not None
                ):
                    inner_mouth_protection_256 = t256_near(
                        inner_mouth_protection_512.unsqueeze(0)
                    ).squeeze(0)

                (
                    img_mask_256,
                    mask_forcalc_256,
                    mask_forcalc_dill_256,
                    outpred_noFP_256,
                ) = self.models_processor.apply_dfl_xseg(
                    img_xseg_256,
                    -parameters["DFLXSegSizeSlider"],
                    mouth_256 if mouth_256 is not None else 0,
                    parameters,
                    inner_mouth_mask=inner_mouth_protection_256,
                    yaw_deg=guard_yaw_deg,
                )

                if img_mask_256.shape[-1] != swap_mask.shape[-1]:
                    _r_xs = self._get_cached_resize_bilinear_aa(
                        swap_mask.shape[-2], swap_mask.shape[-1]
                    )
                    img_mask_res = _r_xs(img_mask_256)
                    outpred_noFP_res = _r_xs(outpred_noFP_256)
                else:
                    img_mask_res = img_mask_256
                    outpred_noFP_res = outpred_noFP_256

                mask_forcalc_512 = t512_mask(mask_forcalc_256)
                mask_forcalc_dill_512 = t512_mask(mask_forcalc_dill_256)

                mask_forcalc_512 = 1 - mask_forcalc_512
                mask_forcalc_dill_512 = 1 - mask_forcalc_dill_512
                calc_mask = mask_forcalc_512
                calc_mask_dill = mask_forcalc_dill_512

                if swap_mask_noFP.shape[-1] != outpred_noFP_res.shape[-1]:
                    swap_mask_noFP = self._get_cached_resize_bilinear_aa(
                        outpred_noFP_res.shape[-2], outpred_noFP_res.shape[-1]
                    )(swap_mask_noFP)

                # Alineación del blur de borde (importado de dev edc27bf):
                # el Occluder estándar difumina el swap_mask global, suavizando
                # los bordes duros del border_mask. DFLXSeg difumina su máscara
                # internamente, dejando afilados los bordes base del swap_mask.
                # Aplicamos el blur aquí para suavizar los límites ANTES de
                # multiplicar XSeg, evitando doble difuminado de los bordes
                # internos de XSeg.
                if not parameters.get("OccluderEnableToggle", False):
                    _xseg_blur = parameters.get("OccluderXSegBlurSlider", 0)
                    if _xseg_blur > 0:
                        _xseg_k = _xseg_blur * 2 + 1
                        _xseg_sigma = (_xseg_blur + 1) * 0.2
                        _xseg_gauss = self._get_cached_gaussian_blur(
                            _xseg_k, _xseg_sigma
                        )
                        swap_mask = _xseg_gauss(swap_mask)
                        swap_mask_noFP = _xseg_gauss(swap_mask_noFP)

                swap_mask_noFP.mul_(1.0 - outpred_noFP_res)
                swap_mask.mul_(1.0 - img_mask_res)
            else:
                calc_mask = t512_mask(swap_mask.clone()).clamp(0, 1)
                calc_mask_dill = calc_mask.clone()
                mask_forcalc_512 = calc_mask.clone()

            mask_autocolor = calc_mask.clone()
            mask_autocolor = mask_autocolor > 0.05

            if _swap_core_perf is not None:
                _swap_core_perf.mark("sc_dfl_xseg_calc_masks")

            self._forget_auto_restore_if_off(parameters, face_restorer_param_bucket_id)

            # Auto Restore (First Pass)
            if (
                parameters["FaceRestorerEnableToggle"]
                and parameters["FaceRestorerAutoEnableToggle"]
            ):
                assert swap_original is not None, (
                    "swap_original must be set when FaceRestorerEnableToggle is active"
                )
                alpha_restorer = float(parameters["FaceRestorerBlendSlider"]) / 100.0
                adjust_sharpness = float(
                    parameters["FaceRestorerAutoSharpAdjustSlider"]
                )
                scale_factor = round(tform.scale, 2)
                automasktoggle = parameters["FaceRestorerAutoMaskEnableToggle"]
                automaskadjust = parameters[
                    "FaceRestorerAutoSharpMaskAdjustDecimalSlider"
                ]
                automaskblur = 2

                alpha_auto, blur_value = self.face_restorer_auto(
                    original_face_512,
                    swap_original,
                    swap_restorecalc,
                    alpha_restorer,
                    adjust_sharpness,
                    scale_factor,
                    debug,
                    mask_forcalc_512,
                    automasktoggle,
                    automaskadjust,
                    automaskblur,
                    hold=self._auto_restore_hold_key(
                        parameters, 1, face_restorer_param_bucket_id, scale_factor
                    ),
                )

                if blur_value > 0:
                    kernel_size = 2 * blur_value + 1
                    sigma = blur_value * 0.1
                    swap = self._get_cached_gaussian_blur(kernel_size, sigma)(
                        swap_original
                    )
                    debug_info["Restore1"] = f": {-blur_value:.2f}"
                elif isinstance(alpha_auto, torch.Tensor):
                    swap = swap_restorecalc * alpha_auto + swap_original * (
                        1 - alpha_auto
                    )
                elif alpha_auto != 0:
                    swap = swap_restorecalc * alpha_auto + swap_original * (
                        1 - alpha_auto
                    )
                    if debug:
                        debug_info["Restore1"] = f": {alpha_auto * 100:.2f}"
                else:
                    swap = swap_original
                    if debug:
                        debug_info["Restore1"] = f": {alpha_auto * 100:.2f}"

            elif parameters["FaceRestorerEnableToggle"]:
                assert swap_original is not None, (
                    "swap_original must be set when FaceRestorerEnableToggle is active"
                )
                alpha_restorer = float(parameters["FaceRestorerBlendSlider"]) / 100.0
                swap = (
                    torch.lerp(
                        swap_original.float(), swap_restorecalc.float(), alpha_restorer
                    )
                    .to(swap_restorecalc.dtype)
                    .contiguous()
                )

            # Expression Restorer (After First)
            if (
                parameters["FaceExpressionEnableBothToggle"]
                and (
                    parameters["FaceExpressionLipsToggle"]
                    or parameters["FaceExpressionEyesToggle"]
                    or parameters["FaceExpressionBrowsToggle"]
                    or parameters["FaceExpressionGeneralToggle"]
                    or parameters.get("FaceExpressionModeSelection", "Advanced")
                    == "Simple"
                    or parameters.get("FaceExpressionModeSelection", "Advanced")
                    == "Recast"
                )
                and parameters["FaceExpressionBeforeTypeSelection"]
                == "After First Restorer"
            ):
                if (
                    parameters.get("FaceExpressionModeSelection", "Advanced")
                    == "Recast"
                ):
                    swap = self.frame_edits.apply_perform_recast(
                        original_face_512,
                        swap,
                        cast(dict, parameters),
                        driving_kps=kps_all_crop,
                        control=control,
                    )
                else:
                    swap = self.frame_edits.apply_face_expression_restorer(
                        original_face_512,
                        swap,
                        cast(dict, parameters),
                        driving_kps=kps_all_crop,
                        control=control,
                    )

            # Face Editor (After First)
            if (
                parameters["FaceEditorEnableToggle"]
                and self.local_control_state_from_feeder.get(
                    "edit_enabled", True
                )  # FW-RACE-02
                and parameters["FaceEditorBeforeTypeSelection"]
                == "After First Restorer"
            ):
                editor_mask = swap_mask.clone()
                swap = (
                    torch.lerp(original_face_512.float(), swap.float(), editor_mask)
                    .to(swap.dtype)
                    .contiguous()
                )
                swap = self.frame_edits.swap_edit_face_core(
                    swap,
                    swap_restorecalc,
                    parameters,
                    control,
                )
                if swap_mask_noFP.shape[-1] != swap.shape[-1]:
                    swap_mask = self._get_cached_resize_bilinear_aa(
                        swap.shape[-2], swap.shape[-1]
                    )(swap_mask_noFP)
                else:
                    swap_mask = swap_mask_noFP

            swap = self._apply_face_shaping_if_enabled(
                swap,
                kps_ref,
                parameters,
                "After First Restorer",
                pre_swap_applied=_pre_swap_shaped,
            )

            # Second Denoiser pass - After First Restorer
            if control.get("DenoiserAfterFirstRestorerToggle", False):
                swap = self._apply_denoiser_pass(
                    swap, control, "AfterFirst", kv_map, color_mask=mask_forcalc_512
                )

            swap = swap.float()

            # --- RESTORATION 2 ---
            # FW-QUAL-01/02: duplicated ~60-line block extracted to _apply_restorer_with_auto
            if (
                parameters["FaceRestorerEnable2Toggle"]
                and not parameters["FaceRestorerEnable2EndToggle"]
            ):
                swap_original2 = swap.clone()
                if self._face_restorer_skip_for_small_face(
                    parameters, float(tform.scale)
                ):
                    swap2 = swap_original2
                else:
                    _rt2 = self._face_restorer_effective_type(
                        parameters,
                        parameters["FaceRestorerType2Selection"],
                        float(tform.scale),
                        is_live_stream=self._is_live_stream_face_input(),
                    )
                    swap2 = self._apply_facerestorer_maybe_offloaded(
                        swap,
                        control,
                        parameters,
                        parameters["FaceRestorerDetType2Selection"],
                        _rt2,
                        parameters["FaceRestorerBlend2Slider"],
                        parameters["FaceFidelityWeight2DecimalSlider"],
                        control["DetectorScoreSlider"],
                        kps_ref,
                        slot_id=2,
                        dmd_landmarks_68_crop=dmd_lm68_crop,
                        blend_dst=blend_dst,
                    )
                swap = self._apply_restorer_with_auto(
                    swap,
                    swap2,
                    swap_original2,
                    original_face_512,
                    mask_forcalc_512,
                    parameters,
                    tform.scale,
                    debug,
                    debug_info,
                    slot_id=2,
                    param_bucket_id=face_restorer_param_bucket_id,
                )

            # Expression (After Second)
            if (
                parameters["FaceExpressionEnableBothToggle"]
                and (
                    parameters["FaceExpressionLipsToggle"]
                    or parameters["FaceExpressionEyesToggle"]
                    or parameters["FaceExpressionBrowsToggle"]
                    or parameters["FaceExpressionGeneralToggle"]
                    or parameters.get("FaceExpressionModeSelection", "Advanced")
                    == "Simple"
                    or parameters.get("FaceExpressionModeSelection", "Advanced")
                    == "Recast"
                )
                and parameters["FaceExpressionBeforeTypeSelection"]
                == "After Second Restorer"
            ):
                if (
                    parameters.get("FaceExpressionModeSelection", "Advanced")
                    == "Recast"
                ):
                    swap = self.frame_edits.apply_perform_recast(
                        original_face_512,
                        swap,
                        cast(dict, parameters),
                        driving_kps=kps_all_crop,
                        control=control,
                    )
                else:
                    swap = self.frame_edits.apply_face_expression_restorer(
                        original_face_512,
                        swap,
                        cast(dict, parameters),
                        driving_kps=kps_all_crop,
                        control=control,
                    )

            # Editor (After Second)
            if (
                parameters["FaceEditorEnableToggle"]
                and self.local_control_state_from_feeder.get(
                    "edit_enabled", True
                )  # FW-RACE-02
                and parameters["FaceEditorBeforeTypeSelection"]
                == "After Second Restorer"
            ):
                editor_mask = t512_mask(swap_mask).clone()
                swap = (
                    torch.lerp(original_face_512.float(), swap.float(), editor_mask)
                    .to(swap.dtype)
                    .contiguous()
                )
                swap = self.frame_edits.swap_edit_face_core(
                    swap,
                    swap,
                    parameters,
                    control,
                )
                if swap_mask_noFP.shape[-1] != swap.shape[-1]:
                    swap_mask = self._get_cached_resize_bilinear_aa(
                        swap.shape[-2], swap.shape[-1]
                    )(swap_mask_noFP)
                else:
                    swap_mask = swap_mask_noFP

            swap = self._apply_face_shaping_if_enabled(
                swap,
                kps_ref,
                parameters,
                "After Second Restorer",
                pre_swap_applied=_pre_swap_shaped,
            )

            # --- AUTO COLOR (Mask 512) ---
            phase("AutoColor Transfer")
            # FW-QUAL-12: AutoColorEnableToggle runs here — BEFORE FaceParser mask is applied
            # to the global swap_mask (the EndingColorTransfer runs at the end, AFTER the
            # FaceParser end-pass and the final swap_mask re-calculation, so it operates on a
            # tighter mask that excludes eyes/mouth/hairline etc.).

            # Q-QUAL-03: build a smoothed reference face for AutoColor to reduce per-frame flicker.
            # Key by target embedding bytes so each target face has its own EMA history.
            original_face_for_color = original_face_512
            if parameters.get("AutoColorEnableToggle", False) and valid_t_e is not None:
                _ema_key = valid_t_e.tobytes()
                _face_f = original_face_512.float()
                _curr_mean = _face_f.mean(dim=(1, 2), keepdim=True)
                _curr_std = _face_f.std(dim=(1, 2), keepdim=True) + 1e-6
                if _ema_key in self._color_stats_ema:
                    self._color_stats_ema.move_to_end(_ema_key)
                    _prev = self._color_stats_ema[_ema_key]
                    _ema_mean = (
                        self._COLOR_EMA_ALPHA * _curr_mean
                        + (1.0 - self._COLOR_EMA_ALPHA) * _prev["mean"]
                    )
                    _ema_std = (
                        self._COLOR_EMA_ALPHA * _curr_std
                        + (1.0 - self._COLOR_EMA_ALPHA) * _prev["std"]
                    )
                else:
                    _ema_mean, _ema_std = _curr_mean, _curr_std
                    # LRU eviction before inserting a new entry
                    if len(self._color_stats_ema) >= self._COLOR_STATS_EMA_MAX:
                        self._color_stats_ema.popitem(last=False)
                self._color_stats_ema[_ema_key] = {
                    "mean": _ema_mean.detach(),
                    "std": _ema_std.detach(),
                }
                # Remap original_face to have smoothed colour statistics
                original_face_for_color = (
                    ((_face_f - _curr_mean) / _curr_std * _ema_std + _ema_mean)
                    .clamp(0, 255)
                    .to(original_face_512.dtype)
                )

            if parameters.get("AutoColorEnableToggle", False):
                if parameters["AutoColorTransferTypeSelection"] == "Test":
                    swap = faceutil.histogram_matching(
                        original_face_for_color,
                        swap,
                        parameters["AutoColorBlendAmountSlider"],
                    )
                elif parameters["AutoColorTransferTypeSelection"] == "Test_Mask":
                    swap = faceutil.histogram_matching_withmask(
                        original_face_for_color,
                        swap,
                        mask_autocolor,
                        parameters["AutoColorBlendAmountSlider"],
                    )
                elif parameters["AutoColorTransferTypeSelection"] == "DFL_Test":
                    swap = faceutil.histogram_matching_DFL_test(
                        original_face_for_color,
                        swap,
                        parameters["AutoColorBlendAmountSlider"],
                    )
                elif parameters["AutoColorTransferTypeSelection"] == "DFL_Orig":
                    swap = faceutil.histogram_matching_DFL_Orig(
                        original_face_for_color,
                        swap,
                        mask_autocolor,
                        parameters["AutoColorBlendAmountSlider"],
                    )
                elif (
                    parameters["AutoColorTransferTypeSelection"] == "AdaIN_Statistical"
                ):
                    swap = faceutil.apply_adain_color_transfer(
                        swap,
                        original_face_for_color,
                        mask_autocolor,
                        parameters["AutoColorBlendAmountSlider"],
                    )

            # --- TRANSFER TEXTURE ---
            phase("Transfer Texture")
            if parameters.get("TransferTextureEnableToggle", False):
                # 1. Ensure resolutions match target 512x512
                if swap.shape[-1] != 512:
                    swap = t512_mask(swap)
                    swap_mask = t512_mask(swap_mask)
                    swap_mask_noFP = t512_mask(swap_mask_noFP)

                mask_input_vgg = t128_mask(calc_mask.clone())
                mask_vgg_512 = torch.ones(
                    (1, 512, 512),
                    dtype=torch.float32,
                    device=self.models_processor.get_effective_torch_device(),
                )

                TextureFeatureLayerTypeSelection = "combo_relu3_3_relu3_1"
                upper_thresh = parameters["TextureUpperLimitSlider"] / 100.0

                # 2. VGG Mask Processing
                if parameters.get("ExcludeOriginalVGGMaskEnableToggle", False):
                    # Fetch threshold values from UI
                    thr = (
                        parameters["VGGMaskThresholdSlider"]
                        if parameters.get("ExcludeVGGMaskEnableToggle", False)
                        else 0
                    )
                    soft = 100
                    mode = "smooth"

                    # Retrieve BOTH the thresholded mask and the raw normalized difference (Size: 128x128)
                    mask_vgg_raw, diff_norm_texture_raw = (
                        self.models_processor.apply_vgg_mask_simple(
                            swap,
                            original_face_512,
                            mask_input_vgg,
                            center_pct=thr,
                            softness_pct=soft,
                            feature_layer=TextureFeatureLayerTypeSelection,
                            mode=mode,
                        )
                    )

                    # Upscale to 512x512 IMMEDIATELY to prevent tensor mismatch
                    mask_vgg_512 = t512_mask(mask_vgg_raw).clamp(0.0, 1.0)
                    diff_norm_texture_512 = t512_mask(diff_norm_texture_raw).clamp(
                        0.0, 1.0
                    )

                    # Fallback to the raw difference texture if manipulation is disabled (Restoring old behavior)
                    if not parameters.get("ExcludeVGGMaskEnableToggle", False):
                        mask_vgg_512 = diff_norm_texture_512.clone()

                    # Optional VGG specific blur
                    if parameters.get("TextureBlendAmountSlider", 0) > 0:
                        b = parameters["TextureBlendAmountSlider"]
                        mask_vgg_512 = self._get_cached_gaussian_blur(
                            b * 2 + 1, (b + 1) * 0.2
                        )(mask_vgg_512.float())

                # 3. Features Exclusion Logic (Eyes, Mouth, etc.)
                if parameters.get("ExcludeMaskEnableToggle", False):
                    # texture_exclude_512: 1 means KEEP texture (skin), 0 means REMOVE texture (eyes/mouth)
                    feature_mask = texture_exclude_512.clone().float()

                    # This creates a smooth gradient transition instead of a harsh binary cut-off.
                    if parameters.get("ExcludeOriginalVGGMaskEnableToggle", False):
                        blur_val = parameters.get("FaceParserBlurTextureSlider", 0)
                        if blur_val > 0:
                            kernel_size = int(blur_val * 2 + 1)
                            sigma = max((blur_val + 1) * 0.2, 1e-6)
                            feature_mask = self._get_cached_gaussian_blur(
                                kernel_size, sigma
                            )(feature_mask)

                    # Combine VGG mask with the spatial FaceParser mask
                    if parameters.get("ExcludeOriginalVGGMaskEnableToggle", False):
                        # Clamp upper limits to protect extreme highlights/differences
                        mask_vgg_512 = torch.where(
                            mask_vgg_512 >= upper_thresh, upper_thresh, mask_vgg_512
                        )

                    mask_final_512 = (
                        torch.max(
                            mask_vgg_512 * (1.0 - feature_mask), 1.0 - calc_mask_dill
                        )
                    ).clamp(0.0, 1.0)

                elif parameters.get("ExcludeOriginalVGGMaskEnableToggle", False):
                    # Clamp upper limits to protect extreme highlights/differences
                    mask_vgg_512 = torch.where(
                        mask_vgg_512 >= upper_thresh, upper_thresh, mask_vgg_512
                    )
                    # Protect background if no spatial exclusion is active
                    mask_final_512 = torch.max(
                        mask_vgg_512, 1.0 - calc_mask_dill
                    ).clamp(0.0, 1.0)

                else:
                    # Fallback to raw mask if everything is disabled
                    mask_final_512 = (1.0 - mask_forcalc_512).clamp(0.0, 1.0)

                # FW-QUAL-03: dead-code block converted from triple-quoted string to comments.
                # 4. Final Mask Smoothing (Applied only ONCE at the end) — disabled / superseded
                # if parameters.get("FaceParserBlurTextureSlider", 0) > 0:
                #     orig_m = mask_final_512.clone()
                #     b_fp = parameters["FaceParserBlurTextureSlider"]
                #     kernel_size = int(b_fp * 2 + 1)
                #     gauss = v2.GaussianBlur(kernel_size, (b_fp + 1) * 0.2)
                #     mask_final_512 = gauss(mask_final_512.type(torch.float32))
                #     # Restore sharp inner boundaries while softening the gradients
                #     mask_final_512 = torch.max(mask_final_512, orig_m).clamp(0.0, 1.0)
                # 5. AutoColor Backup Logic
                if parameters.get("AutoColorEnableToggle", False):
                    swap_texture_backup = swap.clone()
                else:
                    swap_texture_backup = faceutil.histogram_matching_DFL_Orig(
                        original_face_512, swap.clone(), mask_autocolor, 100
                    )

                # 5. Gradient / Texture Generation Settings
                TransferTextureKernelSizeSlider = 12
                TransferTextureSigmaDecimalSlider = 4.00
                TransferTextureWeightSlider = 1
                TransferTexturePhiDecimalSlider = 9.7
                TransferTextureGammaDecimalSlider = 0.5

                if parameters.get("TransferTextureModeEnableToggle", False):
                    TransferTextureLambdSlider = 8
                    TransferTextureThetaSlider = 8
                else:
                    TransferTextureLambdSlider = 2
                    TransferTextureThetaSlider = 1

                clip_limit = (
                    parameters["TransferTextureClipLimitDecimalSlider"]
                    if parameters.get("TransferTextureClaheEnableToggle", False)
                    else 0.0
                )
                alpha_clahe = parameters["TransferTextureAlphaClaheDecimalSlider"]
                grid_size = (4, 4)
                global_gamma = parameters["TransferTexturePreGammaDecimalSlider"]
                global_contrast = parameters["TransferTexturePreContrastDecimalSlider"]

                gradient_texture = self.gradient_magnitude(
                    original_face_512,
                    calc_mask_dill,
                    TransferTextureKernelSizeSlider,
                    TransferTextureWeightSlider,
                    TransferTextureSigmaDecimalSlider,
                    TransferTextureLambdSlider,
                    TransferTextureGammaDecimalSlider,
                    TransferTexturePhiDecimalSlider,
                    TransferTextureThetaSlider,
                    clip_limit,
                    alpha_clahe,
                    grid_size,
                    global_gamma,
                    global_contrast,
                )

                gradient_texture = faceutil.histogram_matching_DFL_Orig(
                    original_face_512, gradient_texture, mask_autocolor, 100
                )

                if parameters["FaceParserBlurTextureSlider"] > 0:
                    orig = mask_final_512.clone()
                    _b_fp = parameters["FaceParserBlurTextureSlider"]
                    mask_final_512 = self._get_cached_gaussian_blur(
                        _b_fp * 2 + 1, (_b_fp + 1) * 0.2
                    )(mask_final_512.type(torch.float32))
                    mask_final_512 = torch.max(mask_final_512, orig).clamp(0.0, 1.0)
                # 6. Final Blending
                # alpha_t modulates the overall strength, w determines the per-pixel application map
                alpha_t = parameters["TransferTextureBlendAmountSlider"] / 100.0
                w = alpha_t * (1.0 - mask_final_512)
                w = w.clamp(0.0, 1.0)

                swap = (swap_texture_backup * (1.0 - w) + gradient_texture * w).clamp(
                    0, 255
                )
                texture_mask_view = (1.0 - mask_final_512).clone()

            # --- DIFFERENCING ---
            phase("Differencing")
            if parameters.get("DifferencingEnableToggle", False):
                if swap.shape[-1] != 512:
                    swap = t512_mask(swap)
                    swap_mask = t512_mask(swap_mask)
                    swap_mask_noFP = t512_mask(swap_mask_noFP)

                diff_mask_128 = t128_mask(calc_mask.clone())
                swapped_face_resized = swap.clone()
                original_face_resized = original_face_512.clone()
                FeatureLayerTypeSelection = "combo_relu3_3_relu3_1"

                lower_thresh = parameters["DifferencingLowerLimitThreshSlider"] / 100.0
                upper_thresh = parameters["DifferencingUpperLimitThreshSlider"] / 100.0
                middle_value = parameters["DifferencingMiddleLimitValueSlider"] / 100.0
                upper_value = parameters["DifferencingUpperLimitValueSlider"] / 100.0

                mask_diff_128, diff_norm_texture = (
                    self.models_processor.apply_perceptual_diff_onnx(
                        swapped_face_resized,
                        original_face_resized,
                        diff_mask_128,
                        lower_thresh,
                        0,
                        upper_thresh,
                        upper_value,
                        middle_value,
                        FeatureLayerTypeSelection,
                        False,
                    )
                )

                eps = 1e-6
                inv_lower = 1.0 / max(lower_thresh, eps)
                inv_mid = 1.0 / max((upper_thresh - lower_thresh), eps)
                inv_high = 1.0 / max((1.0 - upper_thresh), eps)

                res_low = diff_norm_texture * inv_lower * middle_value
                res_mid = middle_value + (
                    diff_norm_texture - lower_thresh
                ) * inv_mid * (upper_value - middle_value)
                res_high = upper_value + (
                    diff_norm_texture - upper_thresh
                ) * inv_high * (1.0 - upper_value)

                piece = torch.where(
                    diff_norm_texture < lower_thresh,
                    res_low,
                    torch.where(diff_norm_texture > upper_thresh, res_high, res_mid),
                )

                mask512 = t512_mask(piece)
                if parameters.get("DifferencingBlendAmountSlider", 0) > 0:
                    b = parameters["DifferencingBlendAmountSlider"]
                    mask512 = self._get_cached_gaussian_blur(b * 2 + 1, (b + 1) * 0.2)(
                        mask512.float()
                    )

                mask512 = torch.max((mask512), 1 - calc_mask_dill)
                mask512.clamp_(0, 1)

                swap = (
                    torch.lerp(original_face_512.float(), swap.float(), mask512)
                    .clamp_(0, 255)
                    .to(swap.dtype)
                    .contiguous()
                )
                diff_mask = 1 - mask512.clone()

            # Face Editor (After Texture Transfer)
            if (
                parameters["FaceEditorEnableToggle"]
                and self.local_control_state_from_feeder.get(
                    "edit_enabled", True
                )  # FW-RACE-02
                and parameters["FaceEditorBeforeTypeSelection"]
                == "After Texture Transfer"
            ):
                editor_mask = t512_mask(swap_mask).clone()
                if swap.shape[-1] != 512:
                    swap = t512_mask(swap)

                swap = (
                    torch.lerp(original_face_512.float(), swap.float(), editor_mask)
                    .to(swap.dtype)
                    .contiguous()
                )
                swap = self.frame_edits.swap_edit_face_core(
                    swap,
                    swap,
                    parameters,
                    control,
                )

                if swap_mask_noFP.shape[-1] != swap.shape[-1]:
                    swap_mask = self._get_cached_resize_bilinear_aa(
                        swap.shape[-2], swap.shape[-1]
                    )(swap_mask_noFP)
                else:
                    swap_mask = swap_mask_noFP

            swap = self._apply_face_shaping_if_enabled(
                swap,
                kps_ref,
                parameters,
                "After Texture Transfer",
                pre_swap_applied=_pre_swap_shaped,
            )

            # --- COLOR CORRECTIONS ---
            phase("Color Adjustments")
            if parameters["ColorEnableToggle"]:
                swap = torch.unsqueeze(swap, 0).contiguous()
                swap = v2.functional.adjust_gamma(
                    swap, parameters["ColorGammaDecimalSlider"], 1.0
                )
                swap = torch.squeeze(swap)
                swap = swap.permute(1, 2, 0).type(torch.float32)

                del_color = torch.tensor(
                    [
                        parameters["ColorRedSlider"],
                        parameters["ColorGreenSlider"],
                        parameters["ColorBlueSlider"],
                    ],
                    device=self.models_processor.get_effective_torch_device(),
                )
                swap += del_color
                swap = torch.clamp(swap, min=0.0, max=255.0)
                swap = swap.permute(2, 0, 1) / 255.0

                swap = v2.functional.adjust_brightness(
                    swap, parameters["ColorBrightnessDecimalSlider"]
                )
                swap = v2.functional.adjust_contrast(
                    swap, parameters["ColorContrastDecimalSlider"]
                )
                swap = v2.functional.adjust_saturation(
                    swap, parameters["ColorSaturationDecimalSlider"]
                )
                swap = v2.functional.adjust_sharpness(
                    swap, parameters["ColorSharpnessDecimalSlider"]
                )
                swap = v2.functional.adjust_hue(
                    swap, parameters["ColorHueDecimalSlider"]
                )

                swap = swap * 255.0

            swap = swap.float()

            # --- RESTORATION 2 (END) ---
            phase("Masks and Blending")
            # FW-QUAL-01/02: duplicated ~60-line block extracted to _apply_restorer_with_auto
            if (
                parameters["FaceRestorerEnable2Toggle"]
                and parameters["FaceRestorerEnable2EndToggle"]
            ):
                swap_original2 = swap.clone()
                if self._face_restorer_skip_for_small_face(
                    parameters, float(tform.scale)
                ):
                    swap2 = swap_original2
                else:
                    _rt2e = self._face_restorer_effective_type(
                        parameters,
                        parameters["FaceRestorerType2Selection"],
                        float(tform.scale),
                        is_live_stream=self._is_live_stream_face_input(),
                    )
                    swap2 = self._apply_facerestorer_maybe_offloaded(
                        swap,
                        control,
                        parameters,
                        parameters["FaceRestorerDetType2Selection"],
                        _rt2e,
                        parameters["FaceRestorerBlend2Slider"],
                        parameters["FaceFidelityWeight2DecimalSlider"],
                        control["DetectorScoreSlider"],
                        kps_ref,
                        slot_id=2,
                        dmd_landmarks_68_crop=dmd_lm68_crop,
                        blend_dst=blend_dst,
                    )
                swap = self._apply_restorer_with_auto(
                    swap,
                    swap2,
                    swap_original2,
                    original_face_512,
                    mask_forcalc_512,
                    parameters,
                    tform.scale,
                    debug,
                    debug_info,
                    slot_id=2,
                    param_bucket_id=face_restorer_param_bucket_id,
                )

            # --- MOUTH ENHANCEMENT & ALIGNMENT (POST-RESTORER) ---
            if parameters.get("MouthParserStretchAfterToggle", False):
                mouth_overlay_pkg = None
                if hasattr(self.models_processor, "face_masks"):
                    # 'swap' now contains the fully restored face
                    mouth_overlay_pkg = (
                        self.models_processor.face_masks.get_mouth_overlay(
                            swap, original_face_512, parameters
                        )
                    )

                if mouth_overlay_pkg is not None:
                    overlay_rgb, overlay_mask = mouth_overlay_pkg
                    if overlay_rgb is not None and overlay_mask is not None:
                        if overlay_rgb.shape[-1] != swap.shape[-1]:
                            _r_ov = self._get_cached_resize_bilinear_aa(
                                swap.shape[-2], swap.shape[-1]
                            )
                            overlay_rgb = _r_ov(overlay_rgb)
                            overlay_mask = _r_ov(overlay_mask.unsqueeze(0)).squeeze(0)

                        swap = swap * (1.0 - overlay_mask) + overlay_rgb * overlay_mask

            # --- FACE PARSER (END) ---
            if parameters.get("FaceParserEnableToggle") and parameters.get(
                "FaceParserEndToggle"
            ):
                out = self.models_processor.process_masks_and_masks(
                    swap,
                    original_face_512,
                    parameters,
                    control,
                )

                FaceParser_mask = out.get("FaceParser_mask", None)

                if FaceParser_mask is not None:
                    if FaceParser_mask.shape[-1] != swap_mask.shape[-1]:
                        FaceParser_mask = self._get_cached_resize_bilinear_aa(
                            swap.shape[-2], swap.shape[-1]
                        )(FaceParser_mask)

                    swap_mask.mul_(FaceParser_mask)

            # Recalculate AutoColor Mask
            calc_mask = t512_mask(swap_mask.clone()).clamp(0, 1)
            mask_autocolor = calc_mask.clone()
            mask_autocolor = mask_autocolor > 0.05

            # AutoColor End (EndingColorTransfer)
            if parameters.get("EndingColorTransferEnableToggle", False):
                if parameters["EndingColorTransferTypeSelection"] == "Test":
                    swap = faceutil.histogram_matching(
                        original_face_512,
                        swap,
                        parameters["EndingColorBlendAmountSlider"],
                    )
                elif parameters["EndingColorTransferTypeSelection"] == "Test_Mask":
                    swap = faceutil.histogram_matching_withmask(
                        original_face_512,
                        swap,
                        mask_autocolor,
                        parameters["EndingColorBlendAmountSlider"],
                    )
                elif parameters["EndingColorTransferTypeSelection"] == "DFL_Test":
                    swap = faceutil.histogram_matching_DFL_test(
                        original_face_512,
                        swap,
                        parameters["EndingColorBlendAmountSlider"],
                    )
                elif parameters["EndingColorTransferTypeSelection"] == "DFL_Orig":
                    swap = faceutil.histogram_matching_DFL_Orig(
                        original_face_512,
                        swap,
                        mask_autocolor,
                        parameters["EndingColorBlendAmountSlider"],
                    )
                elif (
                    parameters["EndingColorTransferTypeSelection"]
                    == "AdaIN_Statistical"
                ):
                    swap = faceutil.apply_adain_color_transfer(
                        swap,
                        original_face_512,
                        mask_autocolor,
                        parameters["EndingColorBlendAmountSlider"],
                    )

            # Third denoiser pass - After all restorations, colour corrections and
            # ending colour transfer.  Placed last so no subsequent colour operation
            # can undo the denoiser's normalisation and cause a visible colour shift.
            if control.get("DenoiserAfterRestorersToggle", False):
                swap = self._apply_denoiser_pass(
                    swap, control, "After", kv_map, color_mask=mask_forcalc_512
                )

            if _swap_core_perf is not None:
                _swap_core_perf.mark("sc_restore_color_fx")

            # Final blending
            if (
                parameters["FinalBlendAdjEnableToggle"]
                and parameters["FinalBlendAmountSlider"] > 0
            ):
                final_blur_strength = parameters["FinalBlendAmountSlider"]
                kernel_size = 2 * final_blur_strength + 1
                sigma = final_blur_strength * 0.1
                swap = self._get_cached_gaussian_blur(kernel_size, sigma)(swap)

            if (
                parameters.get("FinalBorderBlendEnableToggle", False)
                and int(parameters.get("FinalBorderBlendAmountSlider", 0)) > 0
            ):
                border_blur_strength = int(parameters["FinalBorderBlendAmountSlider"])
                kernel_size = int(2 * border_blur_strength + 1)
                padding = border_blur_strength
                sigma = float(max(border_blur_strength * 0.2, 1e-6))
                blurred_swap = v2.functional.gaussian_blur(
                    swap, kernel_size=[kernel_size, kernel_size], sigma=[sigma, sigma]
                )
                dilation = F.max_pool2d(
                    swap_mask, kernel_size=kernel_size, stride=1, padding=padding
                )
                erosion = -F.max_pool2d(
                    -swap_mask, kernel_size=kernel_size, stride=1, padding=padding
                )
                raw_border_band = dilation - erosion
                smooth_border_mask = v2.functional.gaussian_blur(
                    raw_border_band,
                    kernel_size=[kernel_size, kernel_size],
                    sigma=[sigma, sigma],
                ).clamp_(0.0, 1.0)
                swap = (
                    torch.lerp(swap.float(), blurred_swap.float(), smooth_border_mask)
                    .to(swap.dtype)
                    .contiguous()
                )

            # Only on a swapped face, never when swap_core just edits the original.
            _iris_color_active = parameters.get("IrisColorEnableToggle", False) and (
                valid_s_e is not None
                or (swapper_model == "DeepFaceLive (DFM)" and bool(dfm_model_name))
            )

            # Tint before JPEG / BlockShift / ColorNoise so the iris gets the same artefacts
            # as the rest of the face. Smaller swaps are tinted later, once upscaled to
            # 512: tinting them here would blur the iris edge.
            if _iris_color_active and swap.shape[-1] == 512:
                swap = iris_color.apply(swap, parameters, self)
                _iris_color_active = False

            # Artefacts: Jpeg
            if parameters["JPEGCompressionEnableToggle"]:
                jpeg_q = int(parameters["JPEGCompressionAmountSlider"])
                if jpeg_q != 100:
                    s = float(tform.scale)
                    gamma = 0.60
                    strength = 0.80
                    q_min = 14
                    q_max = 100

                    jpeg_q_eff = faceutil._map_jpeg_quality(
                        base_q=jpeg_q,
                        face_scale=s,
                        gamma=gamma,
                        strength=strength,
                        q_min=q_min,
                        q_max=q_max,
                    )
                    if debug:
                        debug_info["JPEG Quality"] = f"{jpeg_q_eff}"

                    # FW-BUG-14: renamed swap2 -> swap_jpeg in JPEG block
                    swap_jpeg = faceutil.jpegBlur(swap, jpeg_q_eff)
                    blend = parameters["JPEGCompressionBlendSlider"] / 100.0
                    swap = (
                        torch.lerp(swap.float(), swap_jpeg.float(), blend)
                        .to(swap.dtype)
                        .contiguous()
                    )

            # Artefacts: BlockShift
            if parameters["BlockShiftEnableToggle"]:
                base_quality = parameters["BlockShiftAmountSlider"]
                max_px = parameters["BlockShiftMaxAmountSlider"]

                # FW-BUG-14: renamed swap2 -> swap_blockshift in BlockShift block
                swap_blockshift = self.apply_block_shift_gpu_jitter(
                    swap,
                    block_size=base_quality,
                    max_amount_pixels=float(max_px),
                    seed=1337,
                )

                block_shift_blend = parameters["BlockShiftBlendAmountSlider"] / 100.0
                swap = (
                    torch.lerp(swap.float(), swap_blockshift.float(), block_shift_blend)
                    .to(swap.dtype)
                    .contiguous()
                )

            if parameters["ColorNoiseDecimalSlider"] > 0:
                swap = swap.to(torch.float32)
                noise = (
                    (torch.rand_like(swap, dtype=torch.float32) - 0.5)
                    * 2
                    * parameters["ColorNoiseDecimalSlider"]
                )
                swap = torch.clamp(swap + noise, 0.0, 255.0)

            # FW-PERF-14: only run the FFT/pooling analysis when debug output will be shown
            if debug and control.get("AnalyseImageEnableToggle", False):
                image_analyse_swap = self.analyze_image(swap)
                # FW-QUAL-07: flatten image analysis dict into individual debug keys
                for _k, _v in image_analyse_swap.items():
                    debug_info[f"JS:{_k}"] = _v

            if debug and debug_info:
                one_liner = ", ".join(
                    f"{key}={value}" for key, value in debug_info.items()
                )
                print(f"[DEBUG] {one_liner}")

            if parameters.get("SwapLightTouchEnableToggle", False):
                swap = faceutil.swap_light_touch_chw_uint8(swap, parameters)

            if native_swap_mask is not None and native_mask_strength > 0.0:
                swap_mask = self._apply_hyperswap_native_mask(
                    swap_mask, native_swap_mask, native_mask_strength
                )

            if is_perspective_crop:
                if _iris_color_active:
                    swap = iris_color.apply(t512_mask(swap), parameters, self)
                if _swap_core_perf is not None:
                    _swap_core_perf.mark("sc_perspective_out")
                    self._merge_swap_core_perf_stages_from_collector(_swap_core_perf)
                    if _env_flag("VISIOMASTER_PERF_SWAP_CORE"):
                        _swap_core_perf.emit(
                            self.frame_number, self.name, "[PERF-SWAP-CORE]"
                        )
                return t512_mask(swap), t512_mask(swap_mask), None

            # Mask Post-Processing (Final Blend)
            _omb = parameters["OverallMaskBlendAmountSlider"]
            try:
                _omb_f = float(_omb)
            except (TypeError, ValueError):
                _omb_f = 0.0
            if _omb_f > 0.0:
                swap_mask = self._get_cached_gaussian_blur(
                    int(_omb_f * 2 + 1), (_omb_f + 1) * 0.2
                )(swap_mask)

            if border_mask.shape[-1] != swap_mask.shape[-1]:
                border_mask = self._get_cached_resize_bilinear_aa(
                    swap_mask.shape[-2], swap_mask.shape[-1]
                )(border_mask)

            swap_mask = torch.mul(swap_mask, border_mask)

            if swap.shape[-1] != 512:
                swap = t512_mask(swap)
                swap_mask = t512_mask(swap_mask)

            if _iris_color_active:
                swap = iris_color.apply(swap, parameters, self)

            # Hair Matting (MODNet): keep the target's own hair out from under the
            # swapped face (or just soften the hairline band), right before the
            # composite multiply so every downstream blend sees the adjusted mask.
            if parameters.get("HairMattingEnableToggle", False):
                try:
                    swap_mask = self.models_processor.face_mattings.apply_hair_matting(
                        swap_mask,
                        original_face_512,
                        parameters,
                        self.video_processor.hair_mask_smoother,
                        _hair_face,
                        self.stop_event.is_set,
                    )
                except Exception as e:
                    print(f"[WARN] Hair matting skipped: {e}")

            # Un-premultiplied face (same space as swap) for optional Poisson edge blend at paste.
            swap_opaque = swap.clone()

            swap = torch.mul(swap, swap_mask)

            # --- VIEW MODES ---
            original_face_512_clone = None
            if self.is_view_face_compare:
                original_face_512_clone = original_face_512.clone()
                original_face_512_clone = original_face_512_clone.type(torch.uint8)
                original_face_512_clone = original_face_512_clone.permute(1, 2, 0)

            swap_mask_clone = None
            if self.is_view_face_mask:
                mask_show_type = parameters["MaskShowSelection"]
                if mask_show_type == "swap_mask":
                    if (
                        parameters["FaceEditorEnableToggle"]
                        and self.local_control_state_from_feeder.get(
                            "edit_enabled", True
                        )  # FW-RACE-02
                    ):
                        swap_mask_clone = torch.ones_like(swap_mask).clone()
                    else:
                        swap_mask_clone = swap_mask.clone()
                elif mask_show_type == "diff":
                    swap_mask_clone = diff_mask.clone()
                elif mask_show_type == "texture":
                    swap_mask_clone = texture_mask_view.clone()

                if swap_mask_clone is not None:
                    if swap_mask_clone.shape[-1] != 512:
                        swap_mask_clone = t512_mask(swap_mask_clone)
                    swap_mask_clone = torch.sub(1, swap_mask_clone)
                    swap_mask_clone = torch.cat(
                        (swap_mask_clone, swap_mask_clone, swap_mask_clone), 0
                    )
                    swap_mask_clone = swap_mask_clone.permute(1, 2, 0)
                    swap_mask_clone = torch.mul(swap_mask_clone, 255.0).type(
                        torch.uint8
                    )

            if _swap_core_perf is not None:
                _swap_core_perf.mark("sc_tail_view_maskpost")

            phase("Paste Back")
            # --- UNTRANSFORM (PASTE BACK): ROI + affine on patch (faster than full-frame warp)
            _tinv = cast(np.ndarray, tform.inverse.params)
            if alphaface_scale_val != 1.0:
                scale_matrix = np.array(
                    [
                        [alphaface_scale_val, 0.0, 256.0 * (1.0 - alphaface_scale_val)],
                        [0.0, alphaface_scale_val, 256.0 * (1.0 - alphaface_scale_val)],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float32,
                )
                _tinv = _tinv @ scale_matrix
            tform_paste = trans.SimilarityTransform(matrix=_tinv)
            IM512 = _tinv[0:2, :]
            corners = np.array([[0, 0], [0, 511], [511, 0], [511, 511]])

            x = IM512[0][0] * corners[:, 0] + IM512[0][1] * corners[:, 1] + IM512[0][2]
            y = IM512[1][0] * corners[:, 0] + IM512[1][1] * corners[:, 1] + IM512[1][2]

            left = floor(np.min(x))
            if left < 0:
                left = 0
            top = floor(np.min(y))
            if top < 0:
                top = 0
            right = ceil(np.max(x))
            if right > img.shape[2]:
                right = img.shape[2]
            bottom = ceil(np.max(y))
            if bottom > img.shape[1]:
                bottom = img.shape[1]

            pad_w = max(0, img.shape[2] - 512)
            pad_h = max(0, img.shape[1] - 512)
            assert self.interpolation_Untransform is not None
            # Warp only the face region of the frame; the full-frame warp below
            # is the reference path for inputs the fast one does not take.
            _untransform_mode = (
                "bilinear"
                if self.interpolation_Untransform == v2.InterpolationMode.BILINEAR
                else "nearest"
                if self.interpolation_Untransform == v2.InterpolationMode.NEAREST
                else ""
            )
            _roi_warped = faceutil.affine_paste_roi(
                [swap[0:3], swap_opaque[0:3], swap_mask[0:1]],
                [_untransform_mode, _untransform_mode, "bilinear"],
                tform_paste.rotation * 57.2958,
                (tform_paste.translation[0], tform_paste.translation[1]),
                tform_paste.scale,
                (swap.shape[-2] + pad_h, swap.shape[-1] + pad_w),
                (top, bottom, left, right),
            )
            if _roi_warped is not None:
                swap, swap_opaque, swap_mask = _roi_warped
            else:
                swap = v2.functional.pad(swap, (0, 0, pad_w, pad_h))
                swap = v2.functional.affine(
                    swap,
                    tform_paste.rotation * 57.2958,
                    (tform_paste.translation[0], tform_paste.translation[1]),
                    tform_paste.scale,
                    0,
                    interpolation=self.interpolation_Untransform,
                    center=(0, 0),
                )
                swap = swap[0:3, top:bottom, left:right]

                swap_opaque = v2.functional.pad(swap_opaque, (0, 0, pad_w, pad_h))
                swap_opaque = v2.functional.affine(
                    swap_opaque,
                    tform_paste.rotation * 57.2958,
                    (tform_paste.translation[0], tform_paste.translation[1]),
                    tform_paste.scale,
                    0,
                    interpolation=self.interpolation_Untransform,
                    center=(0, 0),
                )
                swap_opaque = swap_opaque[0:3, top:bottom, left:right]

                swap_mask = v2.functional.pad(swap_mask, (0, 0, pad_w, pad_h))
                swap_mask = v2.functional.affine(
                    swap_mask,
                    tform_paste.rotation * 57.2958,
                    (tform_paste.translation[0], tform_paste.translation[1]),
                    tform_paste.scale,
                    0,
                    interpolation=v2.InterpolationMode.BILINEAR,
                    center=(0, 0),
                )
                swap_mask = swap_mask[0:1, top:bottom, left:right]
            swap_mask_minus = swap_mask.clone()
            swap_mask_minus = torch.sub(1, swap_mask)

            img_crop = img[0:3, top:bottom, left:right]
            orig_roi_rgb = (
                img_crop.detach().cpu().contiguous()
                if parameters.get("PoissonRingEdgeEnableToggle", False)
                and float(parameters.get("PoissonRingEdgeAmountSlider", 0)) > 0
                else None
            )

            img_crop = torch.mul(swap_mask_minus, img_crop)

            swap = torch.add(swap, img_crop)
            swap = swap.type(torch.uint8)
            swap = swap.clamp(0, 255)

            if orig_roi_rgb is not None:
                _pa = float(parameters.get("PoissonRingEdgeAmountSlider", 0)) / 100.0
                if _pa > 0.0:
                    _mode_sel = str(
                        parameters.get("PoissonRingEdgeModeSelection", "Mixed")
                    ).strip()
                    _cv_mode = (
                        cv2.NORMAL_CLONE if _mode_sel == "Normal" else cv2.MIXED_CLONE
                    )
                    _so = swap_opaque.detach().cpu().contiguous()
                    if _so.dtype != torch.uint8:
                        _so = _so.clamp(0, 255).to(torch.uint8)
                    _sm = swap_mask.detach().cpu().contiguous().squeeze(0).numpy()
                    _std = swap.detach().cpu().contiguous()
                    _orig = orig_roi_rgb
                    if _orig.dtype != torch.uint8:
                        _orig = _orig.clamp(0, 255).to(torch.uint8)
                    _perm = lambda t: np.ascontiguousarray(
                        t.permute(1, 2, 0).numpy(), dtype=np.uint8
                    )
                    _bw = float(parameters.get("PoissonRingEdgeBandwidthSlider", 50))
                    _pk = float(parameters.get("PoissonRingEdgePeakScaleSlider", 4))
                    _bsig = float(parameters.get("PoissonRingEdgeMaskBlurSlider", 0))
                    _out_np = faceutil.poisson_ring_edge_blend_numpy(
                        _perm(_orig),
                        _perm(_std),
                        _perm(_so),
                        _sm,
                        _pa,
                        _cv_mode,
                        bandwidth_0_100=_bw,
                        peak_scale=_pk,
                        mask_blur_sigma=_bsig,
                    )
                    swap = (
                        torch.from_numpy(_out_np)
                        .permute(2, 0, 1)
                        .to(device=img.device, dtype=torch.uint8)
                    )

            img[0:3, top:bottom, left:right] = swap

            if _swap_core_perf is not None:
                _swap_core_perf.mark("sc_warp_paste")
                self._merge_swap_core_perf_stages_from_collector(_swap_core_perf)
                if _env_flag("VISIOMASTER_PERF_SWAP_CORE"):
                    _swap_core_perf.emit(
                        self.frame_number, self.name, "[PERF-SWAP-CORE]"
                    )

            return img, original_face_512_clone, swap_mask_clone

        if parameters["FaceRestorerEnableToggle"]:
            swap_original = swap.clone()
            if self._face_restorer_skip_for_small_face(parameters, float(tform.scale)):
                swap_restorecalc = swap_original
                if _swap_core_perf is not None:
                    _swap_core_perf.mark("sc_face_restorer_primary")
                return _swap_core_after_primary_restorer(swap_restorecalc)
            _rt1 = self._face_restorer_effective_type(
                parameters,
                parameters["FaceRestorerTypeSelection"],
                float(tform.scale),
                is_live_stream=self._is_live_stream_face_input(),
            )
            if (
                gather_pre_primary_restorer_tails is not None
                and self._gather_primary_restorer_batch_eligible(
                    parameters, _rt1, control, float(tform.scale)
                )
            ):
                gather_pre_primary_restorer_tails.append(
                    (
                        swap.clone(),
                        swap_original,
                        _swap_core_after_primary_restorer,
                    )
                )
                raise _GatherPrePrimaryRestorer()
            infer_key = self._restorer_infer_cache_key(parameters, control, _rt1)
            # The cache below only serves a single edited frame; during playback
            # the fingerprint would cost nine blocking GPU read-backs per face.
            swap_fp = (
                self._restorer_infer_swap_fingerprint(swap)
                if self.is_single_frame
                else ()
            )
            cached_restorecalc = self._try_reuse_cached_primary_restorer_output(
                infer_key=infer_key,
                face_bucket_id=face_restorer_param_bucket_id,
                swap_fingerprint=swap_fp,
            )
            if cached_restorecalc is not None:
                swap_restorecalc = cached_restorecalc
            else:
                swap_restorecalc = self._apply_primary_facerestorer_maybe_subsampled(
                    swap,
                    parameters,
                    control,
                    kps_ref,
                    dmd_lm68_crop,
                    _rt1,
                    swapper_autores_track_id,
                    face_restorer_param_bucket_id,
                    blend_dst=blend_dst,
                )
                self._store_primary_restorer_infer_cache(
                    swap_restorecalc,
                    infer_key=infer_key,
                    face_bucket_id=face_restorer_param_bucket_id,
                    swap_fingerprint=swap_fp,
                )
        elif _swap_restore_needs_clone:
            swap_restorecalc = swap.clone()
        else:
            swap_restorecalc = swap

        if _swap_core_perf is not None:
            _swap_core_perf.mark("sc_face_restorer_primary")

        return _swap_core_after_primary_restorer(swap_restorecalc)

    @torch.no_grad()
    def gradient_magnitude(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        kernel_size: int,
        weighting_strength: float,
        sigma: float,
        lambd: float,
        gamma: float,
        psi: float,
        theta_count: int,
        clip_limit: float,
        alpha_clahe: float,
        grid_size: tuple[int, int],
        global_gamma: float,
        global_contrast: float,
    ) -> torch.Tensor:
        """
        Calculates the weighted Gabor magnitude for texture transfer.

        Args:
            image: Tensor [C, H, W] in [0..255]
            mask:  Tensor [C, H, W] (0/1)
        Returns:
            Tensor [C, H, W] – weighted Gabor magnitude
        """

        C, H, W = image.shape
        image = image.float() / 255.0
        mask = mask.bool()

        # 1) Global Gamma & Contrast
        if global_gamma != 1.0:
            image = image.pow(global_gamma)
        if global_contrast != 1.0:
            m_gc = image.mean((1, 2), keepdim=True)
            image = (image - m_gc) * global_contrast + m_gc

        # 2) CLAHE in L-channel (with alpha_clahe blending)
        if clip_limit > 0.0:
            image = image.unsqueeze(0).clamp(0, 1)  # [1,3,H,W]
            mask_b3 = mask.unsqueeze(0)  # [1,3,H,W]

            lab = kc.rgb_to_lab(image)  # [1,3,H,W]
            L = lab[:, 0:1, :, :] / 100.0  # [1,1,H,W]

            mb = mask_b3[:, 0:1, :, :]  # [1,1,H,W]
            area_l = mb.sum((2, 3), keepdim=True).clamp(min=1)
            mean_l = (L * mb).sum((2, 3), keepdim=True) / area_l
            Lf = torch.where(mb, L, mean_l)
            Leq = ke.equalize_clahe(
                Lf,
                clip_limit=clip_limit,
                grid_size=grid_size,
                slow_and_differentiable=False,
            ).clamp(0, 1)
            L_blend = alpha_clahe * Leq + (1 - alpha_clahe) * L
            Lnew = torch.where(mb, L_blend, L)

            lab_eq = torch.cat([Lnew * 100.0, lab[:, 1:, :, :]], dim=1)  # [1,3,H,W]
            x_eq = kc.lab_to_rgb(lab_eq)
            image = x_eq.squeeze(0)

        # 3) Gabor Filter setup
        kernel_size = max(1, 2 * kernel_size - 1)
        if theta_count == 10:
            theta_values = torch.tensor([math.pi / 4], device=image.device)
        else:
            theta_values = torch.linspace(
                0, math.pi, theta_count + 1, device=image.device
            )[:-1]

        # 4) Single Gabor Filter call
        magnitude = self.apply_gabor_filter_torch(
            image, kernel_size, sigma, lambd, gamma, psi, theta_values
        )  # [C, H, W]

        # 5) Invert
        max_mv = magnitude.amax((1, 2), keepdim=True)
        inverted = max_mv - magnitude  # [C, H, W]

        # 6) Weighting
        if weighting_strength > 0:
            img_m = image * mask
            weighted = inverted * (
                (1 - weighting_strength) + weighting_strength * img_m
            )
        else:
            weighted = inverted

        return weighted * 255  # [C, H, W]

    def apply_gabor_filter_torch(
        self, image, kernel_size, sigma, lambd, gamma, psi, theta_values
    ):
        """
        Applies Gabor filter bank to image.

        Args:
            image: Tensor [C, H, W]
            theta_values: Tensor [N]
        Returns:
            Tensor [C, H, W]
        """
        C, H, W = image.shape
        image = image.unsqueeze(0)  # → [1, C, H, W]

        N = theta_values.shape[0]

        kernels = self.get_gabor_kernels(
            kernel_size, sigma, lambd, gamma, psi, theta_values, image.device
        )  # [N, 1, k, k]

        # FW-PERF-06: cache expanded kernels keyed by (shape, C) to avoid repeat_interleave overhead
        if not hasattr(self, "_gabor_kernels_cache"):
            from collections import OrderedDict

            self._gabor_kernels_cache = OrderedDict()
        expand_cache_key = (*kernels.shape, C)
        if expand_cache_key not in self._gabor_kernels_cache:
            # FW-MEM-01: bound the LRU cache size
            MAX_GABOR_CACHE = 16
            if len(self._gabor_kernels_cache) >= MAX_GABOR_CACHE:
                self._gabor_kernels_cache.popitem(last=False)
            self._gabor_kernels_cache[expand_cache_key] = kernels.repeat_interleave(
                C, dim=0
            )
        # expand to all channels:
        weight = self._gabor_kernels_cache[expand_cache_key]  # → [N*C, 1, k, k]
        out = F.conv2d(
            image,  # [1, C, H, W]
            weight,
            padding=kernel_size // 2,
            groups=C,  # each channel group gets N filters
        )  # out: [1, N*C, H, W]

        # reshape to [N, C, H, W]:
        out = out.squeeze(0).view(N, C, H, W)
        magnitudes = out.amax(dim=0)
        return magnitudes

    def get_gabor_kernels(
        self, kernel_size, sigma, lambd, gamma, psi, theta_values, device
    ):
        """
        Returns: Tensor [N, 1, k, k]

        FW-QUAL-3: Kernels are cached by parameter tuple so they are only
        rebuilt when the parameters actually change.
        """
        N = theta_values.shape[0]
        cache_key = (
            int(kernel_size),
            float(sigma),
            float(lambd),
            float(gamma),
            float(psi),
            int(N),
            str(device),
        )
        cached = self._gabor_kernels_cache.get(cache_key)
        if cached is not None:
            return cached

        half = kernel_size // 2
        y, x = torch.meshgrid(
            torch.linspace(-half, half, kernel_size, device=device),
            torch.linspace(-half, half, kernel_size, device=device),
            indexing="ij",
        )

        kernels = []
        for theta in theta_values:
            x_theta = x * torch.cos(theta) + y * torch.sin(theta)
            y_theta = -x * torch.sin(theta) + y * torch.cos(theta)

            gb = torch.exp(-0.5 * (x_theta**2 + (gamma**2) * y_theta**2) / sigma**2)
            gb *= torch.cos(2 * math.pi * x_theta / lambd + psi)
            kernels.append(gb)

        result = torch.stack(kernels).unsqueeze(1)  # → [N, 1, k, k]
        # FW-MEM-01: evict oldest entry if cache exceeds limit
        MAX_GABOR_CACHE = 32
        if len(self._gabor_kernels_cache) >= MAX_GABOR_CACHE:
            self._gabor_kernels_cache.popitem(last=False)
        self._gabor_kernels_cache[cache_key] = result
        return result

    def _ensure_laplacian_kernels_on(self, device: torch.device) -> None:
        """Match Laplacian/Sobel conv weights to ``device`` (provider / tensor moves)."""
        if self.kernel_lap.device != device:
            self.kernel_lap = self.kernel_lap.to(device)
            self.kernel_sobel_x = self.kernel_sobel_x.to(device)
            self.kernel_sobel_y = self.kernel_sobel_y.to(device)

    def _get_auto_restore_blur_chain(self) -> list[v2.GaussianBlur]:
        """Lazy-cached GaussianBlur 0..10 for Auto Restore blur fallback (avoids per-hit alloc)."""
        ch = self._auto_restore_blur_chain
        if ch is None:
            max_blur_strength = 10
            self._auto_restore_blur_chain = [
                (
                    v2.GaussianBlur(1, 1e-6)
                    if bs == 0
                    else v2.GaussianBlur(2 * bs + 1, max(float(bs), 1e-6))
                )
                for bs in range(0, max_blur_strength + 1)
            ]
            ch = self._auto_restore_blur_chain
        return ch

    def _sharpness_score_auto_restore(self, image: torch.Tensor) -> dict:
        """sharpness_score on a downsampled image when side > _AUTO_RESTORE_SCORE_MAX_SIDE."""
        cap = self._AUTO_RESTORE_SCORE_MAX_SIDE
        h, w = int(image.shape[-2]), int(image.shape[-1])
        m = max(h, w)
        if m <= cap:
            return self.sharpness_score(image)
        scale = cap / float(m)
        nh = max(1, int(round(h * scale)))
        nw = max(1, int(round(w * scale)))
        small = F.interpolate(
            image.unsqueeze(0).float(), size=(nh, nw), mode="area"
        ).squeeze(0)
        return self.sharpness_score(small)

    @timed("Auto Restore")
    def face_restorer_auto(
        self,
        original_face_512,  # [3,H,W], float in [0..255]
        swap_original,  # [3,H,W]
        swap,  # [3,H,W]
        alpha,  # initial scalar alpha (ignored; we binary search below)
        adjust_sharpness,
        scale_factor,
        debug,
        swap_mask,
        alpha_map_enable: bool = False,
        alpha_map_strength: float = 0.5,
        alpha_map_blur: int = 7,
        hold: tuple | None = None,
    ):
        """Auto-Restorer: Blends between restored and original image based on sharpness.

        ``hold`` (see ``_auto_restore_hold_key``) keeps the strength of the first frames.
        """
        held = None
        if hold is not None:
            held = self.video_processor.auto_restore_hold.get(*hold)
        if held is None:
            held = self._auto_restore_search(
                original_face_512, swap_original, swap, adjust_sharpness
            )
            # A paused frame on its own does not decide for the whole video.
            if hold is not None and not self.is_single_frame:
                held = self.video_processor.auto_restore_hold.add(
                    *hold, self.frame_number, held
                )
        prev_alpha, iteration_blur = held

        # Per-pixel alpha map, derived from sharpness distribution
        if alpha_map_enable and (prev_alpha > 0.0):
            # Build the *final* composite (for a stable map), then sharpness map of it
            swap_final = swap * prev_alpha + swap_original * (1 - prev_alpha)

            s_map = self.sharpness_map(
                swap_final,
                mask=swap_mask,
                tenengrad_thresh=0.05,
                comb_weight=0.5,
                smooth_kernel=alpha_map_blur
                if (alpha_map_blur and alpha_map_blur % 2 == 1)
                else 0,
            )

            # Mean sharpness inside mask (or global)
            if swap_mask is not None:
                m = (
                    (swap_mask if swap_mask.dim() == 2 else swap_mask.squeeze(0))
                    .float()
                    .to(s_map.device)
                )
                denom = m.sum().clamp_min(1.0)
                mu = (s_map * m).sum() / denom
            else:
                mu = s_map.mean()

            # Deviation map around mean, scale around prev_alpha
            dev = (s_map - mu).clamp(-1.0, 1.0)
            alpha_map = prev_alpha * (1.0 + alpha_map_strength * dev)
            alpha_map = alpha_map.clamp(0.0, 1.0)

            # Keep outside-face area at scalar prev_alpha (if a mask is provided)
            if swap_mask is not None:
                m = (
                    (swap_mask if swap_mask.dim() == 2 else swap_mask.squeeze(0))
                    .float()
                    .to(alpha_map.device)
                )
                alpha_map = alpha_map * m + prev_alpha * (1.0 - m)

            return alpha_map.unsqueeze(0), iteration_blur

        # Fallback: scalar like before
        return prev_alpha, iteration_blur

    def _auto_restore_hold_key(
        self,
        parameters: dict,
        slot_id: int,
        param_bucket_id: int | None,
        tform_scale: float,
    ) -> tuple | None:
        """Face and settings a kept Auto Restore strength belongs to; None = every frame."""
        names = _AUTO_RESTORE_SETTINGS[slot_id]
        face_id = self._face_id_by_bucket.get(param_bucket_id or 0)
        if not face_id or not parameters.get(names.hold, True):
            return None
        if self._face_restorer_skip_for_small_face(parameters, tform_scale):
            return None  # Not restored: there is nothing to measure.
        settings = (
            self.video_processor.media_path,
            *(parameters.get(name) for name in names.depends_on),
        )
        return (face_id, slot_id), settings

    def _forget_auto_restore_if_off(
        self, parameters: dict, param_bucket_id: int | None
    ) -> None:
        """Switched off, Auto Restore measures again when it is switched back on."""
        face_id = self._face_id_by_bucket.get(param_bucket_id or 0)
        if not face_id:
            return
        for slot_id, names in _AUTO_RESTORE_SETTINGS.items():
            if not (parameters[names.enable] and parameters[names.auto]):
                self.video_processor.auto_restore_hold.forget((face_id, slot_id))

    def _auto_restore_search(
        self, original_face_512, swap_original, swap, adjust_sharpness
    ) -> tuple[float, int]:
        """Share of the restored face, or blur step, that matches the original sharpness."""
        # Baseline sharpness of original (subsampled when large — see _sharpness_score_auto_restore)
        scores_original = self._sharpness_score_auto_restore(original_face_512)
        score_new_original = (
            scores_original["combined"].item() * 100 + adjust_sharpness / 10.0
        )

        # Binary search for scalar alpha
        alpha = 1.0
        max_iterations = 7
        alpha_min, alpha_max = 0.0, 1.0
        tolerance = 0.5
        min_alpha_change = 0.05
        iteration = 0
        prev_alpha = alpha
        iteration_blur = 0

        while iteration < max_iterations:
            swap2 = swap * alpha + swap_original * (1 - alpha)

            scores_swap = self._sharpness_score_auto_restore(swap2)
            score_new_swap = scores_swap["combined"].item() * 100
            sharpness_diff = score_new_swap - score_new_original

            if abs(sharpness_diff) < tolerance:
                break

            if sharpness_diff < 0:
                if alpha > 0.99:
                    prev_alpha = alpha
                    break
                alpha_min = alpha
                alpha = (alpha + alpha_max) / 2.0
            else:
                alpha_max = alpha
                alpha = (alpha + alpha_min) / 2.0

            # Very small alpha -> blur fallback on base
            if sharpness_diff >= 0 and alpha < 0.07:
                prev_alpha = 0.0
                base = swap_original
                for bs, gaussian_blur in enumerate(self._get_auto_restore_blur_chain()):
                    swap2_blurred = gaussian_blur(base.float())
                    scores_swap_b = self._sharpness_score_auto_restore(swap2_blurred)
                    score_new_swap_b = scores_swap_b["combined"].item() * 100.0
                    sharpness_diff_b = score_new_swap_b - score_new_original

                    if sharpness_diff_b < 0:
                        iteration_blur = 0 if bs == 0 else (bs - 1)
                        break
                    if abs(sharpness_diff_b) <= tolerance:
                        iteration_blur = bs
                        break
                    iteration_blur = bs
                break

            if abs(prev_alpha - alpha) < min_alpha_change:
                prev_alpha = (prev_alpha + alpha) / 2.0
                if abs(prev_alpha) <= 0.05:
                    prev_alpha = 0.0
                break

            prev_alpha = alpha
            iteration += 1

        return prev_alpha, iteration_blur

    def sharpness_score(
        self,
        image: torch.Tensor,
        mask: torch.Tensor = None,
        tenengrad_thresh: float = 0.05,
        comb_weight: float = 0.5,
    ) -> dict:
        """
        Calculates three sharpness metrics on an RGB image:
          1) var_lap: Variance of Laplacian
          2) tten: Thresholded Tenengrad (Proportion of strong edges)
          3) combined: comb_weight*var_lap + (1-comb_weight)*tten

        Args:
            image: Tensor [3, H, W], float in [0..1]
            mask:  optional Tensor [H, W] or [1, H, W] with 1=valid, 0=ignore
            tenengrad_thresh: Threshold for Tenengrad (0..1)
            comb_weight: Weight for var_lap in combination (0..1)

        Returns:
            {
              "var_lap": float Tensor,
              "ttengrad": float Tensor,
              "combined": float Tensor
            }
        """
        image = image.float() / 255.0
        self._ensure_laplacian_kernels_on(image.device)

        # 1) Grayscale [1,1,H,W]
        gray = image.mean(dim=0, keepdim=True).unsqueeze(0)

        # 2) Optional Mask on [H,W]
        if mask is not None:
            m = mask.float()
            if m.dim() == 3:  # [1,H,W]
                m = m.squeeze(0)
        else:
            m = None

        def valid_count(t):
            return m.sum().clamp(min=1.0) if m is not None else t.numel()

        # --- Variance of Laplacian ---
        # OPTIMIZED: Use pre-allocated kernel from VRAM to avoid CPU micro-allocations
        L = F.conv2d(gray, self.kernel_lap, padding=1).squeeze()  # [H,W]
        L2 = L.pow(2)
        if m is not None:
            L = L * m
            L2 = L2 * m
        cnt = valid_count(L2)
        mean_L2 = L2.sum() / cnt
        mean_L = L.sum() / cnt
        var_lap = (mean_L2 - mean_L.pow(2)).clamp(min=0.0)

        # --- Thresholded Tenengrad ---
        # OPTIMIZED: Use pre-allocated kernels
        Gx = F.conv2d(gray, self.kernel_sobel_x, padding=1).squeeze()  # [H,W]
        Gy = F.conv2d(gray, self.kernel_sobel_y, padding=1).squeeze()
        G = (Gx.pow(2) + Gy.pow(2)).sqrt()
        if m is not None:
            G = G * m
        total = cnt
        strong = (G > tenengrad_thresh).float().sum()
        ttengrad = strong / total

        # --- Combined Score ---
        combined = comb_weight * var_lap + (1 - comb_weight) * ttengrad

        return {"var_lap": var_lap, "ttengrad": ttengrad, "combined": combined}

    def sharpness_map(
        self,
        image: torch.Tensor,  # [3,H,W], float in [0..255]
        mask: torch.Tensor | None = None,
        tenengrad_thresh: float = 0.05,
        comb_weight: float = 0.5,
        smooth_kernel: int = 5,  # odd; 0/1 = no blur
    ) -> torch.Tensor:
        """
        Returns a normalized per-pixel sharpness map in [0..1] with shape [H,W].
        Combines Laplacian energy + gradient magnitude (Tenengrad-like).
        """
        eps = 1e-8
        device = image.device
        self._ensure_laplacian_kernels_on(device)

        # [3,H,W] -> [1,1,H,W] gray, range [0..1]
        gray = (image.float() / 255.0).mean(dim=0, keepdim=True).unsqueeze(0)

        # OPTIMIZED: Convs using pre-allocated VRAM kernels
        lap = F.conv2d(gray, self.kernel_lap, padding=1).squeeze(0).squeeze(0)  # [H,W]
        gx = (
            F.conv2d(gray, self.kernel_sobel_x, padding=1).squeeze(0).squeeze(0)
        )  # [H,W]
        gy = F.conv2d(gray, self.kernel_sobel_y, padding=1).squeeze(0).squeeze(0)
        grad = (gx.pow(2) + gy.pow(2)).sqrt()  # [H,W]

        # Robust normalization via percentiles inside mask (if given)
        def robust_norm(x, msk):
            if msk is not None:
                sel = x[msk > 0]
                if sel.numel() < 16:  # fallback if mask tiny
                    sel = x.reshape(-1)
            else:
                sel = x.reshape(-1)
            p5 = (
                torch.quantile(sel, 0.05)
                if sel.numel() > 0
                else torch.tensor(0.0, device=device)
            )
            p95 = (
                torch.quantile(sel, 0.95)
                if sel.numel() > 0
                else torch.tensor(1.0, device=device)
            )
            y = (x - p5) / (p95 - p5 + eps)
            return y.clamp_(0, 1)

        m = None
        if mask is not None:
            m = (mask if mask.dim() == 2 else mask.squeeze(0)).float().to(device)

        lap_n = robust_norm(lap.abs(), m)
        grad_n = robust_norm(grad, m)

        smap = comb_weight * lap_n + (1.0 - comb_weight) * grad_n  # [H,W]

        # Optional smoothing to avoid noisy alpha
        # FW-ROBUST-09: ensure kernel size is odd and at least 3
        if smooth_kernel:
            if smooth_kernel % 2 == 0:
                smooth_kernel += 1
            smooth_kernel = max(3, smooth_kernel)
        if smooth_kernel and smooth_kernel >= 3:
            k = smooth_kernel
            smap3 = smap.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
            gb = self._get_cached_gaussian_blur(k, max(1, k // 2))
            smap = gb(smap3).squeeze(0).squeeze(0)

        return smap.clamp(0, 1)

    @torch.no_grad()
    def apply_block_shift_gpu_jitter(
        self,
        img: torch.Tensor,
        block_size: int,
        max_amount_pixels: float,
        *,
        seed: int = 1337,
        pad_mode: str = "replicate",
        align_corners: bool = True,
    ) -> torch.Tensor:
        """
        MPEG-like Block Jitter: shifts every BxB block field by a
        deterministic (bx, by)-dependent offset in pixels.

        Args:
            img: Tensor [C, H, W] (BGR/RGB agnostic). CPU or CUDA.
            block_size: Block size B (e.g. 8).
            max_amount_pixels: max |Offset| in pixels (applied to both axes).
            seed: global seed for deterministic offsets (frame-stable).
            pad_mode: Padding mode for border (replicate|reflect|zeros).
            align_corners: as in grid_sample.

        Returns:
            Tensor [C, H, W] – same Device/Dtype as input.
        """
        seed = seed + self.frame_number * 17
        assert img.ndim == 3, "expected [C,H,W]"
        C, H, W = img.shape
        device = img.device
        dtype = img.dtype

        # calculate on float32 for grid_sample if necessary
        work = (
            img
            if img.dtype in (torch.float32, torch.float16, torch.bfloat16)
            else img.float()
        )

        # Pad to multiples of B (bottom/right), crop back later
        # FW-BUG-13: use block_size directly as B; old 2**block_size was exponential
        B = max(1, int(block_size))
        H_pad = (B - (H % B)) % B
        W_pad = (B - (W % B)) % B
        if H_pad or W_pad:
            pad = (0, W_pad, 0, H_pad)  # (left, right, top, bottom)
            mode = {
                "replicate": "replicate",
                "reflect": "reflect",
                "zeros": "constant",
            }[pad_mode]
            work = F.pad(work[None], pad=pad, mode=mode).squeeze(0)
        Hp, Wp = work.shape[-2:]

        # Number of blocks
        nby = Hp // B
        nbx = Wp // B

        # --- deterministic offsets per block in range [-max, +max] ---
        # Build block coordinate fields
        by_grid, bx_grid = torch.meshgrid(
            torch.arange(nby, device=device, dtype=torch.float32),
            torch.arange(nbx, device=device, dtype=torch.float32),
            indexing="ij",
        )
        # simple Hash -> [0,1)
        h = torch.sin((bx_grid * 12.9898 + by_grid * 78.233 + float(seed)) * 43758.5453)
        frac = torch.frac(h * 0.5 + 0.5)

        # derive two independent offsets from hash
        # The / 4 scales the slider range to produce subtle MPEG-like block artifacts
        # rather than extreme pixel shifts (slider values of 40-100 become 10-25 px).
        _scaled_max = float(max_amount_pixels) / 4.0
        dx_base = ((frac) * 2.0 - 1.0) * _scaled_max

        # second "source": just another linear combo
        h2 = torch.sin(
            (bx_grid * 96.233 + by_grid * 15.987 + (float(seed) + 101)) * 12345.6789
        )
        frac2 = torch.frac(h2 * 0.5 + 0.5)
        dy_base = ((frac2) * 2.0 - 1.0) * _scaled_max

        # upsample to pixel grid by tiling each block offset BxB
        dx = torch.repeat_interleave(
            torch.repeat_interleave(dx_base, B, dim=0), B, dim=1
        )  # [Hp,Wp]
        dy = torch.repeat_interleave(
            torch.repeat_interleave(dy_base, B, dim=0), B, dim=1
        )  # [Hp,Wp]

        # --- Build Flow-Field for grid_sample ---
        xs = torch.linspace(-1.0, 1.0, Wp, device=device)
        ys = torch.linspace(-1.0, 1.0, Hp, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # [Hp,Wp]
        dx_norm = (2.0 * dx) / max(Wp - 1, 1)
        dy_norm = (2.0 * dy) / max(Hp - 1, 1)

        flow_x = grid_x + dx_norm
        flow_y = grid_y + dy_norm
        flow = torch.stack([flow_x, flow_y], dim=-1)  # [Hp,Wp,2]

        warped = F.grid_sample(
            work[None],
            flow[None],
            mode="bilinear",
            padding_mode="border",
            align_corners=align_corners,
        ).squeeze(0)

        # crop back to original size if padded
        if H_pad or W_pad:
            warped = warped[..., :H, :W]

        if warped.dtype != dtype:
            warped = warped.to(dtype)

        return warped

    def analyze_image(self, image):
        """
        Analyses a CHW uint8 image tensor and returns a dict of quality scores in [0, 1].

        Computed metrics:
          - ``jpeg_artifacts``: High-frequency energy (higher = more ringing/blocking).
          - ``salt_pepper_noise``: Fraction of pixels with sharp local outliers.
          - ``speckle_noise``: Mean local variance (higher = more speckle).
          - ``blur``: Inverted Laplacian edge strength (higher = blurrier).
          - ``low_contrast``: Inverted pixel standard deviation (higher = flatter).
        """
        image = image.float() / 255.0
        C, H, W = image.shape
        grayscale = torch.mean(image, dim=0, keepdim=True)
        analysis = {}
        fft = torch.fft.fft2(grayscale)
        high_freq_energy = torch.mean(torch.abs(fft))
        analysis["jpeg_artifacts"] = min(high_freq_energy.item() / 50, 1.0)
        median_filtered = F.avg_pool2d(grayscale, 3, stride=1, padding=1)
        noise_map = torch.abs(grayscale - median_filtered)
        sp_noise = torch.mean((noise_map > 0.1).float())
        analysis["salt_pepper_noise"] = min(sp_noise.item() * 10, 1.0)
        local_var = F.avg_pool2d(grayscale**2, 5, stride=1, padding=2) - (
            F.avg_pool2d(grayscale, 5, stride=1, padding=2) ** 2
        )
        speckle_noise = torch.mean(local_var)
        analysis["speckle_noise"] = min(speckle_noise.item() * 50, 1.0)

        # OPTIMIZED: Use pre-allocated Laplacian kernel
        laplace_edges = F.conv2d(grayscale.unsqueeze(0), self.kernel_lap, padding=1)
        edge_strength = torch.mean(torch.abs(laplace_edges))
        analysis["blur"] = 1.0 - min(edge_strength.item() * 5, 1.0)
        contrast = grayscale.std()
        analysis["low_contrast"] = 1.0 - min(contrast.item() * 10, 1.0)
        return analysis
