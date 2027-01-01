import contextlib
import threading
import queue
from collections import OrderedDict
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Tuple,
    cast,
    Sequence,
)
import time
import subprocess
from pathlib import Path
import os
import gc
from functools import partial
import shutil
import uuid
from datetime import datetime
import cv2
import psutil
import numpy
import torch
import pyvirtualcam
import math
import copy
import json
from PySide6.QtCore import (
    QObject,
    QRunnable,
    QThread,
    QThreadPool,
    QTimer,
    Signal,
    Slot,
    QEventLoop,
    Qt,
)
from PySide6.QtGui import QPixmap

# Internal project imports
from app.processors.workers.frame_worker import FrameWorker, _env_flag
from app.processors.restorer_loader import is_restorer_loading
from app.processors.step_times import TRACKING, step_times
from app.processors.utils import cuda_sync
from app.processors.video_utils.key_frames import key_frame_args
from app.ui.widgets.actions import graphics_view_actions
from app.ui.widgets.actions import common_actions as common_widget_actions
from app.ui.widgets.actions import video_control_actions
from app.ui.widgets.actions import layout_actions
from app.ui.widgets.actions import list_view_actions
from app.ui.widgets.actions import save_load_actions
from app.ui.widgets import widget_components
from app.ui.widgets.settings_layout_data import CAMERA_BACKENDS
import app.helpers.miscellaneous as misc_helpers
from app.helpers import recording_recovery
from app.helpers.recording_writer import RecordingWriter, wait_while_working
from app.helpers.cuda_timeline import nvtx_range
from app.helpers.gpu_frame import GpuFrame
from app.helpers.auto_restore_hold import AutoRestoreHold
from app.helpers.hair_mask_smoother import HairMaskSmoother
from app.helpers.nvidia_framegen import NVIDIA_FRAMEGEN_METHOD
from app.helpers.sequential_rotate_stabilizer import SequentialRotateStabilizer
from app.helpers.temporal_antiflicker import OrderedAntiFlicker
from app.helpers.swap_all_match import (
    checked_input_face_buttons,
    pinned_indices_from_checked,
    swap_all_assignment_mode,
    swap_all_match_active,
)
from app.helpers.screen_capture import (
    create_screen_capture_from_control,
    mss_available,
)
from app.helpers.typing_helper import (
    ControlTypes,
    FacesParametersTypes,
    ParametersTypes,
)

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow

IssueScanTargetEmbeddings = dict[str, dict[str, numpy.ndarray]]
IssueScanTargetSnapshot = dict[str, dict[str, Any]]


def _bbox_iou_xyxy(a: numpy.ndarray, b: numpy.ndarray) -> float:
    """IoU for two boxes [x1,y1,x2,y2] in pixel space."""
    a = numpy.asarray(a, dtype=numpy.float64).reshape(-1)
    b = numpy.asarray(b, dtype=numpy.float64).reshape(-1)
    if a.shape[0] < 4 or b.shape[0] < 4:
        return 0.0
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    aw = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    bw = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = aw + bw - inter + 1e-6
    return float(inter / union)


def _recognition_cache_env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


LIVE_STREAM_FILE_TYPES = frozenset({"webcam", "screen"})

# Durante la reproducción, ``feeder_control`` es una instantánea al inicio; estas claves
# se toman de ``main_window.control`` en cada fotograma para que activar/desactivar el
# enhancer (y sliders relacionados) surta efecto sin rehacer toda la copia profunda.
_FEEDER_PLAYBACK_LIVE_CONTROL_KEYS = frozenset(
    {
        "FrameEnhancerEnableToggle",
        "FrameEnhancerTypeSelection",
        "FrameEnhancerBlendSlider",
        "FrameEnhancerTemporalSmoothSlider",
        "FrameEnhancerDownToggle",
        "GlobalInputResizeToggle",
        "GlobalInputResizeSizeSelection",
        "DetectorModelSelection",
        "MaxFacesToDetectSlider",
        "DetectorScoreSlider",
        "LandmarkDetectToggle",
        "LandmarkDetectModelSelection",
        "LandmarkDetectScoreSlider",
        "DetectFromPointsToggle",
        "AutoRotationToggle",
        "LandmarkMeanEyesToggle",
        "FaceTrackingEnableToggle",
        "ByteTrackTrackThreshSlider",
        "ByteTrackMatchThreshSlider",
        "ByteTrackTrackBufferSlider",
        "KPSSmoothingEnableToggle",
        "KPSEmaAlphaSlider",
        "RecognitionModelSelection",
        "SequentialTargetMatchEnableToggle",
        "RandomTargetMatchEnableToggle",
        "SequentialStabilizeWithoutTrackingToggle",
        "SequentialInputRotateOffsetSlider",
        "GenderAppearanceFilterSelection",
        "GenderAppearanceMinConfidenceSlider",
        "MuseTalkEnableToggle",
        "MuseTalkBypassToggle",
        "MuseTalkPipelineOrderSelection",
        "MuseTalkHybridAfterStrengthSlider",
        "MuseTalkExtraMarginSlider",
        "MuseTalkFaceIndexSlider",
        "MuseTalkBlendStrengthSlider",
        "MuseTalkBboxShiftSlider",
        "MuseTalkRestoreMouthToggle",
        "MuseTalkRestoreMouthModelSelection",
        "MuseTalkRestoreMouthStrengthSlider",
        "MuseTalkLandmarkCropToggle",
        "MuseTalkFaceParsingToggle",
        "MuseTalkMouthOnlyToggle",
        "MuseTalkMouthPaddingSlider",
        "MuseTalkRepaintTopSlider",
        "MuseTalkCheekWidthSlider",
        "MuseTalkLipColorToggle",
        "MuseTalkLipColorStrengthSlider",
        "MuseTalkMouthWidthSlider",
        "MuseTalkMouthHeightSlider",
        "MuseTalkMouthCentreSlider",
        "PipelineUpscalerEnableToggle",
        "PipelineUpscalerTypeSelection",
        "PipelineUpscalerScaleSelection",
        "PipelineUpscalerColorFixToggle",
        "PipelineUpscalerTiledVaeToggle",
    }
)

# Issue-scan pipeline: only pass detector/landmark/tracking controls into scan workers
# (excludes enhancers, face-editor toggles, and arbitrary marker payload keys).
_ISSUE_SCAN_CONTROL_ALLOWLIST = frozenset(
    {
        "GlobalInputResizeToggle",
        "GlobalInputResizeSizeSelection",
        "DetectorModelSelection",
        "MaxFacesToDetectSlider",
        "DetectorScoreSlider",
        "LandmarkDetectToggle",
        "LandmarkDetectModelSelection",
        "LandmarkDetectScoreSlider",
        "DetectFromPointsToggle",
        "AutoRotationToggle",
        "LandmarkMeanEyesToggle",
        "FaceTrackingEnableToggle",
        "ByteTrackTrackThreshSlider",
        "ByteTrackMatchThreshSlider",
        "ByteTrackTrackBufferSlider",
        "KPSSmoothingEnableToggle",
        "KPSEmaAlphaSlider",
        "RecognitionModelSelection",
        "VR180ModeEnableToggle",
        "PerformanceDetectTrackRoiEnableToggle",
        "PerformanceDetectTrackRoiPadPercentSlider",
        "FaceDetectionIntervalSlider",
        # Legacy / snapshot: used only to pick precomputed embedding variant for issue scan
        "SimilarityTypeSelection",
    }
)

# Settings that change which faces and landmarks playback finds in a frame.
_DETECTION_CONTROLS = tuple(
    sorted(
        _ISSUE_SCAN_CONTROL_ALLOWLIST
        - {"RecognitionModelSelection", "SimilarityTypeSelection"}
        | {
            "DetectorInternalSizeSelection",
            "PerformanceFastDetectEnableToggle",
            "PerformanceFastDetectCapSideSelection",
            "ManualRotationEnableToggle",
            "SequentialTargetMatchEnableToggle",
            "RandomTargetMatchEnableToggle",
        }
    )
)
# About 1-3 KB each.
_PLAYBACK_DETECTIONS_MAX = 5000

# Preview refresh interval while recording; every frame is still written to the file.
EXPORT_PREVIEW_INTERVAL_SEC = 0.1
# Preview: most source time to skip at once when processing is slower than the clip.
PREVIEW_MAX_SKIP_SEC = 1.0
TAIL_TOLERANCE = 30  # BUG-07: 10 was too tight — codec trailing B-frames can cause read
# failures in the last ~10 frames on H.264/H.265 content, dropping valid end frames.
MAX_CONSECUTIVE_ERRORS = (
    300  # Stop reading after this many consecutive frame read failures
)
TAIL_PENDING_STALL_TIMEOUT_SEC = 8.0  # Fallback for stuck unfinished_tasks at tail
# Same, while a worker is still on a frame: loading or building a model can take minutes,
# and giving up then drops every frame that is left.
TAIL_BUSY_STALL_TIMEOUT_SEC = 600.0

# Audio-Video Sync: Always use segmented extraction when frames are skipped (perfect sync)
# Simple extraction used when no frames are skipped (no sync issues)


class Av1ScrubPreviewEmitter(QObject):
    """Delivers FFmpeg scrub previews from a background thread to the GUI thread."""

    frame_ready = Signal(int, object)


def _stop_perf_enabled() -> bool:
    """True when VISIOMASTER_PERF_STOP is set, enabling stop-phase wall-time prints."""
    return os.environ.get("VISIOMASTER_PERF_STOP", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


@contextlib.contextmanager
def _stop_perf_phase(label: str):
    """Times a single stop phase and reports which thread paid for it."""
    if not _stop_perf_enabled():
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        print(
            f"[PERF_STOP] {label}: {(time.perf_counter() - t0) * 1000.0:.1f} ms "
            f"(thread={threading.current_thread().name})",
            flush=True,
        )


class _HeavyStopThread(QThread):
    """Runs feeder/worker joins, subprocess cleanup, capture reopen, and GPU queue cleanup off the GUI thread."""

    def __init__(self, vp: "VideoProcessor") -> None:
        super().__init__(vp)
        self._vp = vp

    def run(self) -> None:
        self._vp._execute_heavy_stop_body()


class _RifeDecoupleRunnable(QRunnable):
    """Runs RIFE preview inference off the GUI thread; result delivered via VideoProcessor signal."""

    def __init__(
        self,
        vp: "VideoProcessor",
        img0_bgr: numpy.ndarray,
        img1_bgr: numpy.ndarray,
        generation: int,
        model_key: str,
        timestep: float,
    ) -> None:
        super().__init__()
        self._vp = vp
        self._img0 = numpy.ascontiguousarray(img0_bgr).copy()
        self._img1 = numpy.ascontiguousarray(img1_bgr).copy()
        self._generation = int(generation)
        self._model_key = str(model_key)
        self._timestep = float(timestep)

    def run(self) -> None:
        vp = self._vp
        mw = vp.main_window
        try:
            with mw.models_processor.model_lock:
                out = mw.models_processor.frame_enhancers.run_rife_preview_interpolate(
                    self._img0,
                    self._img1,
                    timestep=self._timestep,
                    model_key=self._model_key,
                )
            vp.neural_rife_preview_async_done.emit(out, self._generation, None)
        except Exception as e:
            vp.neural_rife_preview_async_done.emit(None, self._generation, e)


# Source frames the NVIDIA preview waits so its in-between frames are ready in time.
NVIDIA_PREVIEW_LATENCY_FRAMES = 2


class _NvidiaFramegenRunnable(QRunnable):
    """All in-between frames of one pair, off the GUI thread (optional nvidia-vfx)."""

    def __init__(
        self,
        vp: "VideoProcessor",
        prev_bgr: numpy.ndarray,
        curr_bgr: numpy.ndarray,
        generation: int,
        steps: int,
    ) -> None:
        super().__init__()
        self._vp = vp
        # Never written to after being stored, so no copies are needed.
        self._prev = prev_bgr
        self._curr = curr_bgr
        self._generation = int(generation)
        self._timesteps = [k / float(steps) for k in range(1, int(steps))]

    def run(self) -> None:
        vp = self._vp
        # Too late for its turn, or the method changed and the generator was unloaded.
        if (
            self._generation < int(vp._neural_rife_applicable_gen) - 1
            or not vp._preview_frame_interpolation_is_nvidia()
        ):
            return
        try:
            fe = vp.main_window.models_processor.frame_enhancers
            out = fe.get_nvidia_preview_framegen().interpolate_many(
                self._prev, self._curr, self._timesteps
            )
            vp.neural_rife_preview_async_done.emit(out, self._generation, None)
        except Exception as e:
            vp.neural_rife_preview_async_done.emit(None, self._generation, e)


class VideoProcessor(QObject):
    """
    Manages all video, image, and webcam processing pipelines.

    This class handles:
    - Reading frames from media (video, image, webcam).
    - Dispatching frames to worker threads (FrameWorker) for processing.
    - Managing the display metronome (QTimer) for smooth playback/recording.
    - Handling default and multi-segment recording via FFmpeg.
    - Controlling the virtual camera (pyvirtualcam) output.
    - Managing audio playback (ffplay) during preview.

    Thread Safety:
    - Critical: Handles `cuda streams` and TensorRT synchronization.
    - Uses `state_lock` to safeguard parameter updates during playback.
    """

    # --- Signals ---
    # Removed QPixmap to ensure thread safety. GUI thread will handle conversion.
    frame_processed_signal = Signal(int, numpy.ndarray, object)
    webcam_frame_processed_signal = Signal(numpy.ndarray, object)
    single_frame_processed_signal = Signal(int, int, numpy.ndarray, object)
    processing_started_signal = Signal()  # Unified signal for any processing start
    processing_stopped_signal = Signal()  # Unified signal for any processing stop
    processing_heartbeat_signal = Signal()  # Emits periodically to show liveness
    # ndarray|None, generation, exception|None — emitted from QThreadPool worker
    neural_rife_preview_async_done = Signal(object, int, object)
    # (success, message) from the background RIFE post-record pass.
    post_record_framegen_done = Signal(bool, str)
    # (success, message, video path, control snapshot) from the FlashVSR+ Turbo pass.
    post_record_upscale_done = Signal(bool, str, str, object)
    # The NVIDIA input upscaler finished loading in its own thread.
    input_upscaler_ready = Signal()

    def __init__(self, main_window: "MainWindow", num_threads=4):
        """
        Initialises the VideoProcessor.

        Sets up all media-state, processing-flag, subprocess, metronome, frame-display,
        and multi-segment recording attributes.  Connects internal worker signals to
        their display/storage slots.

        Args:
            main_window: The application's MainWindow, used to access UI widgets,
                         controls, and the models processor.
            num_threads: Number of persistent FrameWorker pool threads to create for
                         parallel frame processing.
        """
        super().__init__()
        self.main_window = main_window

        self.state_lock = threading.Lock()  # Lock for feeder state
        self.feeder_parameters: FacesParametersTypes | None = None
        self.feeder_control: ControlTypes | None = None
        # Swap-all-by-index stabilizer (ordered detection thread only)
        self._sequential_rotate_lock = threading.Lock()
        self._sequential_rotate_stabilizer = SequentialRotateStabilizer()

        # --- Worker Thread Management ---
        self.num_threads = num_threads
        # Deeper preroll vs num_threads*2: keeps decode → detect → N workers pipelined
        # under load (see VISIOMASTER_PIPELINE_METRICS for queue / ORT lock stats).
        self.preroll_target = max(24, self.num_threads * 3)
        self.max_display_buffer_size = (
            self.preroll_target * 4
        )  # Max frames allowed "in flight" (queued + being displayed)
        self.max_frames_to_display_size = 8  # VP-22: Hard cap on frames_to_display dict

        self.frame_queue: queue.Queue[Any] = queue.Queue(
            maxsize=self.max_display_buffer_size
        )
        # Decode → ordered detection (this queue) → frame_queue (parallel workers)
        self._raw_frame_queue: Optional[queue.Queue[Any]] = None
        self._detection_pipeline_thread: Optional[threading.Thread] = None
        self._feeder_cuda_stream: Optional[torch.cuda.Stream] = None
        # This list will hold our *persistent* worker threads
        self.worker_threads: List[threading.Thread] = []
        # Single-frame (scrubbing) worker — tracked so a new seek can stop the old one
        # before starting a fresh worker, preventing concurrent model inference crashes.
        self._current_single_frame_worker: "FrameWorker | None" = None
        # Reused for synchronous preview (C/V frame step) to avoid per-step worker alloc.
        self._sync_preview_worker: "FrameWorker | None" = None
        self._single_frame_request_generation: int = 0
        self._active_single_frame_request_generation: int = 0
        self._fit_on_single_frame_request_generation: int | None = None
        self._pending_single_frame_request: dict | None = None
        self._single_frame_handoff_timer = QTimer(self)
        self._single_frame_handoff_timer.setInterval(15)
        self._single_frame_handoff_timer.timeout.connect(
            self._try_start_pending_single_frame_worker
        )
        # Cached GPEN/restorer NN output for paused preview — blend-only tweaks reuse it.
        self._restorer_infer_cache: dict[str, Any] | None = None
        self._secondary_swap_preview_cache: dict[str, Any] | None = None
        self._preview_gpu_cleanup_timer = QTimer(self)
        self._preview_gpu_cleanup_timer.setSingleShot(True)
        self._preview_gpu_cleanup_timer.timeout.connect(self._run_preview_gpu_cleanup)

        # --- Media State ---
        self.media_capture: cv2.VideoCapture | None = None
        self.file_type: str | None = None  # "video", "image", "webcam", or "screen"
        self.fps = 0.0  # Target FPS for playback or recording
        self.media_path: str | None = None
        self.media_rotation: int = 0
        self.webcam_index: int = 0  # camera being processed, reopened after a stop
        # Swapper auto-res: last size per ByteTrack id. Shared by the workers, which
        # take turns with the frames and would otherwise settle on different sizes.
        self.swapper_autores_dim_by_track: dict[int, int] = {}
        self.current_frame_number = 0  # The *next* frame to be read/processed
        self.max_frame_number = 0
        # AV1 (av01): lighter, imprecise scrub while dragging the seek slider.
        self.is_av1_codec: bool = False
        self._av1_scrub_preview_last_t: float = 0.0
        self._av1_scrub_queue: "queue.Queue[int]" = queue.Queue(maxsize=1)
        self._av1_scrub_session: int = 0
        self._av1_scrub_worker_lock = threading.Lock()
        self._av1_scrub_worker_running: bool = False
        self._av1_scrub_emitter = Av1ScrubPreviewEmitter(self)
        self._av1_scrub_emitter.frame_ready.connect(
            lambda fn, bgr: video_control_actions.apply_av1_scrub_preview_frame(
                self.main_window, fn, bgr
            )
        )
        self.current_frame: Optional[numpy.ndarray] = (
            None  # The most recently read/processed frame
        )

        # --- Sequential Detection State ---
        self.last_detected_faces: list[dict] = []
        self._smoothed_kps: dict[int, numpy.ndarray] = {}
        self._playback_detections: "OrderedDict[int, tuple]" = OrderedDict()
        self._playback_detections_lock = threading.Lock()
        self._smoothed_dense_kps: dict[int, numpy.ndarray] = {}
        self._smoothed_dense_kps_203: dict[int, numpy.ndarray] = {}

        # --- Processing State Flags ---
        self.processing = False  # MASTER flag: True if playback, recording, or webcam stream is active
        self.recording: bool = False  # True if "default-style" recording is active
        self.is_processing_segments: bool = (
            False  # True if "multi-segment" recording is active
        )
        self.triggered_by_job_manager: bool = False  # For multi-segment job integration
        self.active_output_folder: str = ""

        # --- Subprocesses ---
        self.virtcam: pyvirtualcam.Camera | None = None
        self._virtcam_error_latch: bool = False
        self.recording_sp: subprocess.Popen | None = (
            None  # FFmpeg process for both recording styles
        )
        # Owns the stdin of recording_sp until _finish_recording_writer().
        self._recording_writer: RecordingWriter | None = None
        self.ffplay_sound_sp: subprocess.Popen | None = (
            None  # ffplay process for live audio
        )
        self.ffmpeg_input_sp: subprocess.Popen | None = (
            None  # ffmpeg process that feeds raw frames for recording FPS cap mode
        )
        self.ffmpeg_input_width: int = 0
        self.ffmpeg_input_height: int = 0
        # Set when FFmpeg sends native frames and Python upscales them to this size.
        self._ffmpeg_input_upscale_size: Optional[tuple[int, int]] = None
        self._used_ffmpeg_cap: bool = False
        self._preview_fps_cap_active: bool = False
        # Sequential FFmpeg pipe used only to downscale during decode (no FPS resample).
        self._ffmpeg_scale_input_active: bool = False
        self.ffmpeg_input_prefetched_frame: Optional[numpy.ndarray] = None
        self.tail_pending_stall_start_sec: float = 0.0
        self.tail_force_finalize_due_to_stall: bool = False
        self.recording_source_fps: float = 0.0
        self._async_stop_in_progress: bool = False
        self._heavy_stop_thread: _HeavyStopThread | None = None
        self._stop_context: Dict[str, Any] = {}
        # Slider position computed by the heavy stop body; applied on the GUI thread.
        self._stop_pending_slider_pos: int | None = None
        # When set, the current stop skips the inline GC and debounces it instead.
        self._stop_defer_gpu_gc: bool = False

        # --- Metronome and Timing ---
        self.processing_start_frame: int = (
            0  # The frame number where processing started
        )
        self.last_display_schedule_time_sec: float = (
            0.0  # Used by metronome to prevent drift
        )
        self.target_delay_sec: float = 1.0 / 30.0  # Time between frames for metronome
        self.preroll_timer = QTimer(self)
        self.feeder_thread: threading.Thread | None = (
            None  # The dedicated thread that reads frames and "feeds" the workers
        )
        self.playback_started: bool = False
        self.heartbeat_frame_counter: int = 0  # Counter for heartbeat signal

        # --- Performance Timing ---
        self._last_export_preview_paint = 0.0
        self.start_time = 0.0
        self.end_time = 0.0
        self.playback_display_start_time = (
            0.0  # Time when frames *actually* started displaying
        )
        self.playback_frames_displayed: int = (
            0  # Frames painted in display_next_frame (preview FPS)
        )
        self.play_start_time = 0.0  # Used by default style for audio segmenting
        self.play_end_time = 0.0  # Used by default style for audio segmenting

        # Playback-only: wall-clock master frame index (keeps preview in sync with ffplay)
        self._playback_use_wall_clock: bool = False
        self._playback_clock_t0: float = 0.0
        self._playback_clock_anchor_frame: int = 0
        # Without live sound the clock starts when the first frame is shown.
        self._playback_clock_wait_first_frame: bool = False
        # Preview frames skipped to keep up with the clock: fed frame -> the frame
        # fed before it, and the other way round. Only holds the gaps.
        self._playback_gap_prev: dict[int, int] = {}
        self._playback_gap_next: dict[int, int] = {}
        self._playback_last_fed: int | None = None
        # Last frame of the preview when the file ends before max_frame_number.
        self._playback_input_end: int | None = None
        self._playback_unreadable_from: int | None = None
        self._playback_feed_times: dict[int, float] = {}
        self._playback_latency_sec: float = 0.0
        self._playback_catchup_until: float = 0.0
        # Source frames that go by between two reads, and the unrounded position.
        self._playback_stride: float = 1.0
        self._playback_ideal_frame: float = 0.0
        self._playback_last_read_t: float = 0.0
        self._playback_shown_gap: int = 1
        # Optional: derive wall-clock target from ffplay start + file fps * atempo (preview + live sound)
        self._wall_clock_use_audio_file_rate: bool = False
        self._audio_sync_wall_t0: float = 0.0
        self._audio_sync_anchor_fn: int = 0
        self._audio_sync_fps_file: float = 0.0
        self._audio_sync_rate: float = 1.0
        self._audio_sync_last_seek_monotonic: float = 0.0
        # Optional preview origin: ffplay and the feeder share a keyframe timestamp.
        self.live_sound_seek_time: float | None = None
        # Preview-only playback of job marker pairs. Separate from export segments.
        self.is_playing_segments: bool = False
        self._playback_segments: list[tuple[int, int]] = []
        self._playback_segment_index: int = 0
        self._playback_segment_end: int | None = None
        # First frame of the segment that the live sound has to start from, and when
        # that frame may be shown (0.0: the sound has not been started yet).
        self._segment_sound_frame: int | None = None
        self._segment_sound_show_at: float = 0.0
        self._playback_segment_idle_since: float = 0.0

        # Playback benchmark: one decoded frame, pipeline repeated (preview only; no recording).
        self._playback_benchmark_same_frame_active: bool = False
        self._benchmark_same_frame_anchor_fn: int = 0
        self._benchmark_same_frame_seq: int = 0
        self._benchmark_same_frame_rgb_cache: numpy.ndarray | None = None

        # Adding Cuda Streams for thread safety
        self.feeder_stream = (
            None  # torch.cuda.Stream() if torch.cuda.is_available() else None
        )

        # Main thread writes, feeder thread reads: skip GPU face detect when preview is idle.
        self._feeder_ui_swap_enabled: bool = True
        self._feeder_ui_edit_enabled: bool = True
        self._feeder_ui_face_compare: bool = False
        self._feeder_ui_face_mask: bool = False

        # --- Default Recording State ---
        self.temp_file: str = ""  # Temporary video file (without audio)
        # Lets an interrupted default-style recording be saved on the next start.
        self._recording_journal: recording_recovery.RecordingJournal | None = None
        self.keep_unfinished_recording = False  # Set when the window is closing
        # Counters for accurate duration calculation
        self.frames_written: int = 0  # Number of frames successfully sent to FFmpeg
        self.last_displayed_frame: int | None = (
            None  # Last frame number that was displayed/written
        )

        # --- Frame Skip Tracking ---
        self.skipped_frames: set[int] = (
            set()
        )  # Track which frames were skipped during recording/segment processing
        self.consecutive_read_errors: int = 0  # Count consecutive read failures
        self.max_consecutive_errors: int = (
            MAX_CONSECUTIVE_ERRORS  # Stop after this many consecutive errors
        )
        self.total_skipped_frames: int = 0  # Counter for skipped frames
        self.stopped_by_error_limit: bool = (
            False  # Track if processing stopped due to error limit
        )
        self.manual_dropped_skip_count: int = 0
        self.read_error_skip_count: int = 0

        # --- Multi-Segment Recording State ---
        self.segments_to_process: List[Tuple[int, int]] = []
        self.current_segment_index: int = -1
        self.temp_segment_files: List[str] = []
        self.current_segment_end_frame: int | None = None
        self.segment_temp_dir: str | None = None

        # --- Utility Timers ---
        self.gpu_memory_update_timer = QTimer()
        self.gpu_memory_update_timer.timeout.connect(
            partial(common_widget_actions.update_gpu_memory_progressbar, main_window)
        )

        # --- Frame Display/Storage ---
        self.next_frame_to_display = 0  # The next frame number the UI should display
        # Changed to store ONLY numpy arrays to prevent VRAM memory bloat
        self.frames_to_display: Dict[int, numpy.ndarray] = {}  # Processed video frames
        # Fallback frame cached during slider seek preview so process_current_frame()
        # can use it when the near-EOF re-read fails (OpenCV seek unreliability).
        self._seek_cached_frame: Optional[Tuple[int, numpy.ndarray]] = None
        from app.processors.video_utils.nv_video_codec import set_correct_colors_source

        set_correct_colors_source(self._correct_colors)
        # Playback scrub: UI sets latest target; feeder applies seek without stop_processing().
        self._interactive_playback_seek_pending: int | None = None
        # Feeder: seek target to combine with next read_frame (same lock; see manual drop skip).
        self._feeder_deferred_seek_read: int | None = None

        # Consecutive-frame ArcFace cache: key (frame_num, face_idx) — video pool only.
        self._recognition_cache_by_frame: "OrderedDict[tuple[int, int], dict[str, Any]]" = OrderedDict()
        self._recognition_cache_max: int = 256
        self._recognition_cache_lock = threading.Lock()
        # ByteTrack id → last ArcFace row (survives face-index reordering in det arrays).
        self._recognition_track_last: "OrderedDict[int, dict[str, Any]]" = OrderedDict()
        self._recognition_track_max: int = 128
        # track_id → frame of last *fresh* ArcFace (lazy reuse does not advance this).
        self._recognition_last_arcface_frame: dict[int, int] = {}
        # Scene-cut heuristic: normalized luminance histogram + force-refresh frame index.
        self._scene_cut_hist_prev: numpy.ndarray | None = None
        self._force_arcface_refresh_until_frame: int = -1
        # ByteTrack id → frame index when that detection last had a swap target match
        # (ArcFace cap priority + optional matched-only stride reuse).
        self._recognition_track_last_matched_frame: dict[int, int] = {}
        # Phase 7: last wall time each ONNX model key was used (unload idle).
        self._model_last_used_mono: dict[str, float] = {}
        self.webcam_frames_to_display: queue.Queue[Tuple[numpy.ndarray, Any]] = (
            queue.Queue()
        )  # (processed BGR frame, pipeline profile or None)

        self.frames_pipeline_profile: Dict[int, Any] = {}
        # Swapped-face boxes per frame (written by workers) for the anti-flicker pass.
        self.frame_face_boxes: Dict[int, Any] = {}
        self._face_antiflicker = OrderedAntiFlicker()
        self.hair_mask_smoother = HairMaskSmoother()
        # Kept through pauses, seeks and recordings: only new settings start it over.
        self.auto_restore_hold = AutoRestoreHold()

        # EMA across consecutive *display-ordered* frames when frame enhancer + temporal
        # smooth are on (mitigates per-frame SR flicker; safe with multi-worker decode).
        self._enhancer_temporal_prev_frame: numpy.ndarray | None = None
        self._enhancer_temporal_prev_fn: int | None = None

        # Preview-only: K lerped blends between prev and current, then full frame
        # (K+1 display ticks per processed frame). Recording still receives only full frames.
        self._preview_frame_gen_pending: Tuple[numpy.ndarray, int, Any] | None = None
        self._preview_frame_gen_substep: int = 0  # blends shown; full when substep == K
        self._preview_frame_gen_prev: numpy.ndarray | None = None
        self._preview_frame_gen_prev_fn: int | None = None

        # Decoupled preview: presenter interpolates prev → curr over a short monotonic crossfade
        # after each new processed frame (w only increases until curr is full; never eases back to prev).
        self._smooth_decouple_prev: numpy.ndarray | None = None
        self._smooth_decouple_curr: numpy.ndarray | None = None
        self._smooth_decouple_crossfade_t0: float = 0.0
        self._smooth_decouple_ema_dt: float = 1.0 / 30.0
        self._smooth_decouple_last_arrival_t: float | None = None
        self._smooth_decouple_last_fn: int = 0
        self._smooth_decouple_profile: Any = None
        # Subtick index 0..S-1: same metronome drives S paints per source frame (no separate QTimer).
        self._smooth_decouple_substep: int = 0

        # Neural decoupled preview: RIFE(prev, curr) async; presenter blends prev→mid→curr in time.
        self._neural_decouple_prev: numpy.ndarray | None = None
        self._neural_decouple_curr: numpy.ndarray | None = None
        self._neural_decouple_rife_mid: numpy.ndarray | None = None
        # NVIDIA: in-between frames by pair, and the first frame of the pair on screen.
        self._nvidia_decouple_mids: dict[int, list[numpy.ndarray]] = {}
        self._nvidia_decouple_base: numpy.ndarray | None = None
        self._nvidia_framegen_warned: bool = False
        self._input_upscale_warned: bool = False
        self._neural_decouple_phase_t0: float = 0.0
        self._neural_decouple_ema_dt: float = 1.0 / 30.0
        self._neural_decouple_last_arrival_t: float | None = None
        self._neural_decouple_last_fn: int = 0
        self._neural_decouple_profile: Any = None
        self._neural_rife_gen_counter: int = 0
        self._neural_rife_applicable_gen: int = 0

        # --- Signal Connections ---
        self.neural_rife_preview_async_done.connect(
            self._on_neural_rife_async_done, Qt.ConnectionType.QueuedConnection
        )
        self.post_record_framegen_done.connect(
            self._on_post_record_framegen_done, Qt.ConnectionType.QueuedConnection
        )
        self.post_record_upscale_done.connect(
            self._on_post_record_upscale_done, Qt.ConnectionType.QueuedConnection
        )
        self.input_upscaler_ready.connect(
            self._on_input_upscaler_ready, Qt.ConnectionType.QueuedConnection
        )
        self.frame_processed_signal.connect(self.store_frame_to_display)
        self.webcam_frame_processed_signal.connect(self.store_webcam_frame_to_display)
        self.single_frame_processed_signal.connect(self.display_current_frame)
        self.single_frame_processed_signal.connect(self.store_single_frame_to_display)
        self.processing_stopped_signal.connect(self._restore_full_preview)

    def _reset_enhancer_temporal_smooth_state(self) -> None:
        """Drop temporal SR smooth state (seek, buffer flush, stop, enhancer off)."""
        self._enhancer_temporal_prev_frame = None
        self._enhancer_temporal_prev_fn = None

    def _reset_preview_frame_generation_state(self) -> None:
        self._preview_frame_gen_pending = None
        self._preview_frame_gen_substep = 0
        self._preview_frame_gen_prev = None
        self._preview_frame_gen_prev_fn = None
        self._reset_smooth_decouple_frame_buffers()

    def _reset_smooth_decouple_frame_buffers(self) -> None:
        self._smooth_decouple_prev = None
        self._smooth_decouple_curr = None
        self._smooth_decouple_crossfade_t0 = 0.0
        self._smooth_decouple_last_arrival_t = None
        self._smooth_decouple_last_fn = 0
        self._smooth_decouple_profile = None
        self._smooth_decouple_substep = 0
        self._reset_neural_decouple_buffers()

    def _reset_neural_decouple_buffers(self) -> None:
        self._neural_decouple_prev = None
        self._neural_decouple_curr = None
        self._neural_decouple_rife_mid = None
        self._nvidia_decouple_mids = {}
        self._nvidia_decouple_base = None
        self._neural_decouple_phase_t0 = 0.0
        self._neural_decouple_ema_dt = 1.0 / 30.0
        self._neural_decouple_last_arrival_t = None
        self._neural_decouple_last_fn = 0
        self._neural_decouple_profile = None
        # Never back to 0: a late result of the previous playback would match again.
        self._neural_rife_gen_counter += 2
        self._neural_rife_applicable_gen = self._neural_rife_gen_counter

    def _preview_frame_gen_wanted(self) -> bool:
        """Frame interpolation is on, and this is not a recording.

        It never reaches the recorded file, and painting the extra frames holds the
        GUI thread and the GIL, which slows the recording down.
        """
        return bool(
            self.main_window.control.get("PreviewFrameGenEnableToggle", False)
        ) and not (self.recording or self.is_processing_segments)

    def _preview_smooth_decouple_linear_active(self) -> bool:
        """True when linear preview interpolation uses the decoupled presenter (always on; no separate toggle)."""
        if self.file_type != "video":
            return False
        if not self._preview_frame_gen_wanted():
            return False
        m = str(
            self.main_window.control.get(
                "FrameInterpolationMethodSelection", "Linear (GPU)"
            )
        )
        return graphics_view_actions.is_linear_preview_interpolation_method(m)

    def _preview_neural_decouple_display_active(self) -> bool:
        if self.file_type != "video":
            return False
        if not self._preview_frame_gen_wanted():
            return False
        return self._preview_frame_interpolation_is_neural()

    def _preview_any_decouple_display_active(self) -> bool:
        return (
            self._preview_smooth_decouple_linear_active()
            or self._preview_neural_decouple_display_active()
        )

    def _preview_steps_per_frame_base(self) -> int:
        """User setting: preview substeps per processed frame (2–6); unifies former K + refresh multiplier."""
        try:
            s = int(
                float(
                    str(
                        self.main_window.control.get(
                            "PreviewInterpolationStepsPerFrameSelection", "2"
                        )
                    ).strip()
                )
            )
        except (TypeError, ValueError):
            s = 2
        return max(2, min(6, s))

    def _smooth_decouple_steps_per_frame_effective(self) -> int:
        """Paints per advanced source frame; capped so fps×S ≤ ~240."""
        s = self._preview_steps_per_frame_base()
        fp = float(self.fps) if self.fps > 0 else 30.0
        s_cap = max(2, int(240.0 / max(fp, 1.0)))
        return max(2, min(int(s), s_cap))

    @staticmethod
    def _smooth_decouple_smoothstep01(t: float) -> float:
        t = max(0.0, min(1.0, float(t)))
        return t * t * (3.0 - 2.0 * t)

    def _smooth_decouple_crossfade_weight(self) -> float:
        """Blend factor for lerp(prev, curr, w): 0 = prev only, 1 = curr only; never decreases until next cut."""
        prev = self._smooth_decouple_prev
        curr = self._smooth_decouple_curr
        if (
            prev is None
            or curr is None
            or prev.shape != curr.shape
            or prev.dtype != curr.dtype
        ):
            return 1.0
        ema = max(float(self._smooth_decouple_ema_dt), 1.0 / 120.0)
        # Crossfade length ~fraction of typical gap between processed frames (clamped for stability).
        window = min(0.13, max(0.02, 0.40 * ema))
        age = time.perf_counter() - self._smooth_decouple_crossfade_t0
        if age >= window:
            return 1.0
        return self._smooth_decouple_smoothstep01(age / window)

    def _smooth_decouple_stop_presenter(self) -> None:
        """Legacy QTimer cleanup (presenter now uses display metronome substeps)."""
        t = getattr(self, "_smooth_decouple_present_timer", None)
        if t is not None:
            try:
                t.stop()
                t.deleteLater()
            except Exception:
                pass
            self._smooth_decouple_present_timer = None  # type: ignore[attr-defined]

    def _smooth_decouple_refresh_presenter_rate(self) -> None:
        """Multiplier changed mid-playback: realign subtick phase."""
        self._smooth_decouple_substep = 0

    def _smooth_decouple_on_metronome_frame(
        self,
        frame: numpy.ndarray,
        frame_number: int,
        profile: Any,
    ) -> None:
        now = time.perf_counter()
        if self._smooth_decouple_curr is not None:
            self._smooth_decouple_prev = numpy.ascontiguousarray(
                self._smooth_decouple_curr
            ).copy()
            if self._smooth_decouple_last_arrival_t is not None:
                dt = now - self._smooth_decouple_last_arrival_t
                self._smooth_decouple_ema_dt = (
                    0.85 * self._smooth_decouple_ema_dt + 0.15 * max(dt, 1.0 / 240.0)
                )
        self._smooth_decouple_curr = numpy.ascontiguousarray(frame).copy()
        self._smooth_decouple_last_arrival_t = now
        self._smooth_decouple_crossfade_t0 = now
        self._smooth_decouple_last_fn = frame_number
        self._smooth_decouple_profile = profile
        td = float(self.target_delay_sec)
        if td > 1e-6:
            self._smooth_decouple_ema_dt = max(self._smooth_decouple_ema_dt, td * 0.35)

    def _smooth_decouple_present_tick(self) -> None:
        if not self.processing or not self._preview_smooth_decouple_linear_active():
            return
        curr = self._smooth_decouple_curr
        if curr is None:
            return
        fn = self._smooth_decouple_last_fn
        profile = self._smooth_decouple_profile
        prev = self._smooth_decouple_prev
        w = self._smooth_decouple_crossfade_weight()
        w_gl = float(w)
        use_gl_blend = (
            prev is not None
            and w_gl < 1.0 - 1e-5
            and self._preview_use_opengl_linear_display()
        )
        if use_gl_blend:
            pixmap = QPixmap()
            graphics_view_actions.update_graphics_view(
                self.main_window,
                pixmap,
                fn,
                gpu_blend=(prev, curr, w_gl),
            )
        elif self._preview_use_opengl_linear_display():
            pixmap = QPixmap()
            graphics_view_actions.update_graphics_view(
                self.main_window,
                pixmap,
                fn,
                gpu_blend=(curr, curr, 1.0),
            )
        else:
            if prev is not None and w_gl < 1.0 - 1e-5:
                blend = self._preview_frame_gen_lerp(prev, curr, w_gl)
            else:
                blend = curr
            if (
                self.file_type == "video"
                and graphics_view_actions.preview_gl_spatial_upscale_preview_enabled(
                    self.main_window
                )
                and graphics_view_actions.ensure_video_preview_opengl_viewport(
                    self.main_window
                )
            ):
                pixmap = QPixmap()
                graphics_view_actions.update_graphics_view(
                    self.main_window,
                    pixmap,
                    fn,
                    preview_frame_bgr=blend,
                )
            else:
                self._show_playback_frame(blend, fn)

    @Slot(object, int, object)
    def _on_neural_rife_async_done(self, out: Any, generation: int, err: Any) -> None:
        if isinstance(out, list):
            # The pair on screen is the previous one, see _nvidia_decouple_frame.
            first = int(self._neural_rife_applicable_gen) - 1
            if int(generation) >= first:
                mids = self._nvidia_decouple_mids
                mids[int(generation)] = out
                for old in [g for g in mids if g < first]:
                    del mids[old]
            return
        if int(generation) != int(self._neural_rife_applicable_gen):
            return
        if err is not None:
            if not self._preview_frame_interpolation_is_nvidia():
                print(f"[WARN] Neural decoupled RIFE: {err}")
            elif not self._nvidia_framegen_warned:
                # Once: a missing package or an unsupported GPU fails on every frame.
                self._nvidia_framegen_warned = True
                print(f"[WARN] NVIDIA frame generation is not working: {err}")
            return
        if out is None:
            return
        try:
            self._neural_decouple_rife_mid = numpy.ascontiguousarray(out).copy()
        except Exception:
            self._neural_decouple_rife_mid = None

    def _neural_decouple_phase_u(self) -> float:
        """0→1 smooth ramp over ~one processed-frame window (matches linear decouple pacing)."""
        prev = self._neural_decouple_prev
        curr = self._neural_decouple_curr
        if (
            prev is None
            or curr is None
            or prev.shape != curr.shape
            or prev.dtype != curr.dtype
        ):
            return 1.0
        ema = max(float(self._neural_decouple_ema_dt), 1.0 / 120.0)
        window = min(0.13, max(0.02, 0.40 * ema))
        age = time.perf_counter() - self._neural_decouple_phase_t0
        if age >= window:
            return 1.0
        return self._smooth_decouple_smoothstep01(age / window)

    def _neural_decouple_composite_frame(self) -> numpy.ndarray:
        """First half: prev→RIFE (or 50% linear fallback); second half: mid→curr."""
        curr = self._neural_decouple_curr
        if curr is None:
            raise RuntimeError("neural decouple: missing curr")
        prev = self._neural_decouple_prev
        if prev is None:
            return curr
        if self._preview_frame_interpolation_is_nvidia():
            return self._nvidia_decouple_frame()
        u = self._neural_decouple_phase_u()
        mid = self._neural_decouple_rife_mid
        if mid is None or mid.shape != curr.shape or mid.dtype != curr.dtype:
            mid = cv2.addWeighted(prev, 0.5, curr, 0.5, 0.0)
        if u <= 0.5:
            return self._preview_frame_gen_lerp(prev, mid, 2.0 * u)
        return self._preview_frame_gen_lerp(mid, curr, 2.0 * u - 1.0)

    def _nvidia_decouple_frame(self) -> numpy.ndarray:
        """Frame of this substep: a source frame, then the in-between frames after it.

        Shows the pair before the newest one, NVIDIA_PREVIEW_LATENCY_FRAMES late:
        the newest is still being generated while the faces are swapped. Playback
        makes up for it with a shorter wait after the live sound starts.
        """
        base = self._nvidia_decouple_base
        if base is None:
            assert self._neural_decouple_prev is not None
            return self._neural_decouple_prev
        k = int(self._smooth_decouple_substep)
        mids = self._nvidia_decouple_mids.get(self._neural_rife_applicable_gen - 1)
        if k <= 0 or not mids:
            return base
        return mids[min(k, len(mids)) - 1]

    def _audio_start_delay_ms(self) -> int:
        """Head start of the live sound, less the delay the preview adds by itself."""
        delay = float(self.main_window.control.get("LiveSoundDelayDecimalSlider"))
        if (
            self._preview_neural_decouple_display_active()
            and self._preview_frame_interpolation_is_nvidia()
            and self.fps > 0
        ):
            delay = max(0.0, delay - NVIDIA_PREVIEW_LATENCY_FRAMES / float(self.fps))
        return int(delay * 1000)

    def _neural_decouple_on_metronome_frame(
        self,
        frame: numpy.ndarray,
        frame_number: int,
        profile: Any,
    ) -> None:
        now = time.perf_counter()
        self._nvidia_decouple_base = self._neural_decouple_prev
        if self._neural_decouple_curr is not None:
            self._neural_decouple_prev = numpy.ascontiguousarray(
                self._neural_decouple_curr
            ).copy()
            if self._neural_decouple_last_arrival_t is not None:
                dt = now - self._neural_decouple_last_arrival_t
                self._neural_decouple_ema_dt = (
                    0.85 * self._neural_decouple_ema_dt + 0.15 * max(dt, 1.0 / 240.0)
                )
        self._neural_decouple_curr = numpy.ascontiguousarray(frame).copy()
        self._neural_decouple_last_arrival_t = now
        self._neural_decouple_phase_t0 = now
        self._neural_decouple_last_fn = frame_number
        self._neural_decouple_profile = profile
        td = float(self.target_delay_sec)
        if td > 1e-6:
            self._neural_decouple_ema_dt = max(self._neural_decouple_ema_dt, td * 0.35)

        self._neural_decouple_rife_mid = None
        self._neural_rife_gen_counter += 1
        g = self._neural_rife_gen_counter
        self._neural_rife_applicable_gen = g

        p = self._neural_decouple_prev
        c = self._neural_decouple_curr
        if (
            p is not None
            and c is not None
            and p.shape == c.shape
            and p.dtype == c.dtype
            and p.dtype == numpy.uint8
            and p.ndim == 3
            and p.shape[2] == 3
        ):
            if self._preview_frame_interpolation_is_nvidia():
                steps = self._smooth_decouple_steps_per_frame_effective()
                QThreadPool.globalInstance().start(
                    _NvidiaFramegenRunnable(self, p, c, g, steps)
                )
                return
            ts = 1.0 / float(self._preview_steps_per_frame_base())
            mk = str(
                self.main_window.control.get(
                    "PreviewNeuralInterpolationModelSelection",
                    "RifePreviewInterp",
                )
            )
            QThreadPool.globalInstance().start(
                _RifeDecoupleRunnable(self, p, c, g, mk, ts)
            )

    def _neural_decouple_present_tick(self) -> None:
        if not self.processing or not self._preview_neural_decouple_display_active():
            return
        curr = self._neural_decouple_curr
        if curr is None:
            return
        fn = self._neural_decouple_last_fn
        try:
            blend = self._neural_decouple_composite_frame()
        except Exception:
            blend = curr
        if (
            self.file_type == "video"
            and graphics_view_actions.preview_gl_spatial_upscale_preview_enabled(
                self.main_window
            )
            and graphics_view_actions.ensure_video_preview_opengl_viewport(
                self.main_window
            )
        ):
            pixmap = QPixmap()
            graphics_view_actions.update_graphics_view(
                self.main_window,
                pixmap,
                fn,
                preview_frame_bgr=blend,
            )
        else:
            self._show_playback_frame(blend, fn)

    @staticmethod
    def _preview_frame_gen_lerp(
        a: numpy.ndarray, b: numpy.ndarray, w: float
    ) -> numpy.ndarray:
        w = max(0.0, min(1.0, float(w)))
        if (
            a.dtype == numpy.uint8
            and b.dtype == numpy.uint8
            and a.shape == b.shape
            and a.ndim == 3
            and a.shape[2] == 3
        ):
            return cv2.addWeighted(a, 1.0 - w, b, w, 0.0)
        return (
            a.astype(numpy.float32) * (1.0 - w) + b.astype(numpy.float32) * w
        ).astype(numpy.uint8)

    def _preview_frame_interpolation_is_neural(self) -> bool:
        """True when a neural model makes the frames: RIFE ONNX or NVIDIA (preview only)."""
        if not self._preview_frame_gen_wanted():
            return False
        m = str(
            self.main_window.control.get(
                "FrameInterpolationMethodSelection", "Linear (GPU)"
            )
        )
        return m in ("Neural (ONNX)", NVIDIA_FRAMEGEN_METHOD)

    def _preview_frame_interpolation_is_nvidia(self) -> bool:
        return (
            self.main_window.control.get("FrameInterpolationMethodSelection")
            == NVIDIA_FRAMEGEN_METHOD
        )

    def _interpolate_live_pair(
        self, prev: numpy.ndarray, frame: numpy.ndarray, timestep: float
    ) -> numpy.ndarray:
        """Neural in-between frame for webcam / screen input."""
        fe = self.main_window.models_processor.frame_enhancers
        if self._preview_frame_interpolation_is_nvidia():
            try:
                return fe.get_nvidia_preview_framegen().interpolate(
                    prev, frame, timestep
                )
            except Exception as e:
                if not self._nvidia_framegen_warned:
                    self._nvidia_framegen_warned = True
                    print(f"[WARN] NVIDIA frame generation is not working: {e}")
                return self._preview_frame_gen_lerp(prev, frame, timestep)
        model_key = self.main_window.control.get(
            "PreviewNeuralInterpolationModelSelection", "RifePreviewInterp"
        )
        return fe.run_rife_preview_interpolate(
            prev, frame, timestep=timestep, model_key=str(model_key)
        )

    def _get_preview_frame_gen_intermediate_count(self) -> int:
        """Blend-only ticks before full frame in coupled paths: K = S − 1 from unified steps (1–5)."""
        if self._preview_frame_interpolation_is_neural():
            return 1
        return max(1, self._preview_steps_per_frame_base() - 1)

    def _preview_use_opengl_linear_display(self) -> bool:
        """Video + linear interpolation: use shader blend in the main viewer (not webcam/virt cam)."""
        if self.file_type != "video":
            return False
        if not graphics_view_actions.preview_linear_gpu_display_enabled(
            self.main_window
        ):
            return False
        bi = getattr(self.main_window, "_video_preview_blend_gl_item", None)
        if bi is not None and getattr(bi, "_gl_failed", False):
            return False
        return graphics_view_actions.ensure_video_preview_opengl_viewport(
            self.main_window
        )

    def _clear_frames_to_display_and_profiles(self) -> None:
        # Explicitly drop array refs so CPython can reclaim RAM sooner than .clear().
        for key in list(self.frames_to_display.keys()):
            arr = self.frames_to_display.pop(key)
            del arr
        self.frames_to_display.clear()
        self.frames_pipeline_profile.clear()
        self.frame_face_boxes.clear()
        self._face_antiflicker.invalidate()
        self.hair_mask_smoother.reset()
        self._reset_enhancer_temporal_smooth_state()
        self._reset_preview_frame_generation_state()

    def _maybe_log_pipeline_metrics(self) -> None:
        """Console snapshot when VISIOMASTER_PIPELINE_METRICS=1 (queue depth + ORT lock stats)."""
        v = os.environ.get("VISIOMASTER_PIPELINE_METRICS", "").strip().lower()
        if v not in ("1", "true", "yes", "on"):
            return
        rq = self._raw_frame_queue
        rq_sz = rq.qsize() if rq is not None else -1
        fq_sz = self._total_frame_queue_size()
        fq_max = int(self.frame_queue.maxsize or 0)
        snap = self.main_window.models_processor.get_ort_pipeline_metrics_snapshot()
        print(
            f"[PIPELINE-METRICS] raw_q={rq_sz} frame_q={fq_sz}/{fq_max} "
            f"ort_window_calls={int(snap['calls'])} "
            f"ort_avg_lock_wait_ms={snap['avg_lock_wait_ms']:.4f} "
            f"ort_avg_held_ms={snap['avg_ort_held_ms']:.4f}",
            flush=True,
        )
        self.main_window.models_processor.reset_ort_pipeline_metrics()

    def _apply_frame_enhancer_temporal_smooth(
        self,
        frame: numpy.ndarray,
        frame_number_to_display: int,
        *,
        is_live_stream: bool,
    ) -> numpy.ndarray:
        """Blend current displayed frame with previous smoothed output (EMA) to reduce SR flicker."""
        ctrl = self.main_window.control
        if not ctrl.get("FrameEnhancerEnableToggle", False):
            self._reset_enhancer_temporal_smooth_state()
            return frame
        try:
            slider = int(ctrl.get("FrameEnhancerTemporalSmoothSlider", 0))
        except (TypeError, ValueError):
            slider = 0
        if slider <= 0:
            self._reset_enhancer_temporal_smooth_state()
            return frame

        strength = (slider / 100.0) * 0.35
        prev = self._enhancer_temporal_prev_frame
        prev_fn = self._enhancer_temporal_prev_fn

        if prev is None or prev.shape != frame.shape or prev.dtype != frame.dtype:
            self._enhancer_temporal_prev_frame = frame.copy()
            self._enhancer_temporal_prev_fn = frame_number_to_display
            return frame

        if not is_live_stream:
            if prev_fn is not None and prev_fn != self._frame_fed_before(
                frame_number_to_display
            ):
                self._enhancer_temporal_prev_frame = frame.copy()
                self._enhancer_temporal_prev_fn = frame_number_to_display
                return frame

        mad = float(
            numpy.mean(
                numpy.abs(frame.astype(numpy.float32) - prev.astype(numpy.float32))
            )
        )
        if mad > 42.0:
            self._enhancer_temporal_prev_frame = frame.copy()
            self._enhancer_temporal_prev_fn = frame_number_to_display
            return frame

        blended = (
            frame.astype(numpy.float32) * (1.0 - strength)
            + prev.astype(numpy.float32) * strength
        )
        out = numpy.clip(blended, 0, 255).astype(frame.dtype)
        self._enhancer_temporal_prev_frame = out.copy()
        self._enhancer_temporal_prev_fn = frame_number_to_display
        return out

    def _face_antiflicker_strength(self) -> Optional[float]:
        """Strength (0-100) when the anti-flicker pass is on, else None."""
        ctrl = self.main_window.control
        if self.file_type != "video" or not ctrl.get(
            "FaceAntiFlickerEnableToggle", False
        ):
            return None
        try:
            return float(ctrl.get("FaceAntiFlickerStrengthSlider", 50))
        except (TypeError, ValueError):
            return 50.0

    def _face_antiflicker_can_prefetch(self) -> bool:
        # The enhancer smoothing runs on the popped frame before this pass and
        # reads it, so it must not be written ahead in the background.
        ctrl = self.main_window.control
        try:
            enhancer_smooth = int(ctrl.get("FrameEnhancerTemporalSmoothSlider", 0))
        except (TypeError, ValueError):
            enhancer_smooth = 0
        return not (
            ctrl.get("FrameEnhancerEnableToggle", False) and enhancer_smooth > 0
        )

    def _prefetch_face_antiflicker(self) -> None:
        """Start smoothing the next buffered frames on the anti-flicker thread."""
        strength = self._face_antiflicker_strength()
        if strength is None or not self._face_antiflicker_can_prefetch():
            return
        while True:
            fn = self._face_antiflicker.next_frame
            if fn is None:
                return
            previous = fn - 1
            fn = self._playback_gap_next.get(previous, fn)
            if fn not in self.frames_to_display:
                return
            self._face_antiflicker.submit(
                fn,
                self.frames_to_display[fn],
                self.frame_face_boxes.pop(fn, None),
                strength,
                previous,
            )

    def _apply_face_antiflicker(
        self, frame: numpy.ndarray, frame_number_to_display: int
    ) -> numpy.ndarray:
        """Motion-compensated smoothing of swapped faces at the ordered display point.

        Usually already done on the anti-flicker thread (see
        ``_prefetch_face_antiflicker``); otherwise it is computed now.
        """
        boxes = self.frame_face_boxes.pop(frame_number_to_display, None)
        if len(self.frame_face_boxes) > 64:
            # Boxes of frames that were skipped or evicted are never displayed.
            for k in [
                k for k in list(self.frame_face_boxes) if k < frame_number_to_display
            ]:
                self.frame_face_boxes.pop(k, None)
        strength = self._face_antiflicker_strength()
        if strength is None:
            if self._face_antiflicker.running:
                self._face_antiflicker.invalidate()
            return frame
        try:
            out = self._face_antiflicker.result(
                frame_number_to_display,
                frame,
                boxes,
                strength,
                self._frame_fed_before(frame_number_to_display),
            )
        except Exception as e:
            print(f"[WARN] Face anti-flicker failed, frame left as is: {e}")
            self._face_antiflicker.invalidate()
            return frame
        self._prefetch_face_antiflicker()
        return out

    @Slot(int, numpy.ndarray, object)
    def store_frame_to_display(self, frame_number, frame, profile=None):
        """Slot to store a processed video/image frame from a worker."""

        self._note_preview_frame_ready(frame_number)
        # Drop stale frames arriving late from slower threads if we already scrubbed or played past them.
        # This prevents RAM bloat and keeps the metronome buffer clean.
        draining_tail = self._is_draining_tail()
        if (
            self.file_type == "video"
            and frame_number < self.next_frame_to_display
            and not draining_tail
        ):
            return

        self.frames_to_display[frame_number] = frame
        if profile is not None:
            self.frames_pipeline_profile[frame_number] = profile
        else:
            self.frames_pipeline_profile.pop(frame_number, None)
        # VP-22: Evict stale frames (already past next_frame_to_display) when the
        # buffer exceeds the soft cap. NEVER evict frames that the metronome still
        # needs — doing so causes a permanent stall.
        while len(self.frames_to_display) > self.max_frames_to_display_size:
            if draining_tail:
                break
            oldest = min(self.frames_to_display)
            if oldest >= self.next_frame_to_display:
                # All stored frames are still needed; cannot evict safely.
                break
            arr = self.frames_to_display.pop(oldest)
            del arr
            self.frames_pipeline_profile.pop(oldest, None)
        if self.file_type == "video":
            self._prefetch_face_antiflicker()

    @Slot(numpy.ndarray, object)
    def store_webcam_frame_to_display(self, frame, profile=None):
        """
        Slot to store a processed webcam frame from a worker.
        For live webcam, we only want the *latest* frame.
        """
        # Clear all pending (old) frames from the queue
        while not self.webcam_frames_to_display.empty():
            try:
                self.webcam_frames_to_display.get_nowait()
            except queue.Empty:
                break

        # Put the new, latest frame in the now-empty queue
        self.webcam_frames_to_display.put((frame, profile))

    @Slot(int, int, numpy.ndarray, object)
    def store_single_frame_to_display(
        self, generation, frame_number, frame, preview_profile
    ):
        if (
            generation != 0
            and generation != self._active_single_frame_request_generation
        ):
            return
        self.store_frame_to_display(frame_number, frame, preview_profile)

    @Slot(int, int, numpy.ndarray, object)
    def display_current_frame(self, generation, frame_number, frame, preview_cache):
        """
        Slot to display a single, specific frame.
        Used after seeking or loading new media. NOT part of the metronome loop.
        """
        if (
            generation != 0
            and generation != self._active_single_frame_request_generation
        ):
            return

        self._smooth_decouple_stop_presenter()

        # During fast scrubbing with AI workers enabled, an older thread might finish processing
        # a frame AFTER the user has already seeked to a newer frame.
        # We must reject these "ghost" frames to prevent the UI from jumping backward.
        if self.file_type == "video" and frame_number != self.next_frame_to_display:
            return

        self._reset_smooth_decouple_frame_buffers()

        use_gl_upscale = (
            self.file_type == "video"
            and graphics_view_actions.preview_gl_spatial_upscale_preview_enabled(
                self.main_window
            )
            and graphics_view_actions.ensure_video_preview_opengl_viewport(
                self.main_window
            )
        )
        if use_gl_upscale:
            pixmap = QPixmap()
        else:
            pixmap = common_widget_actions.get_pixmap_from_frame(
                self.main_window, frame
            )

        if self.main_window.loading_new_media:
            graphics_view_actions.update_graphics_view(
                self.main_window,
                pixmap,
                frame_number,
                reset_fit=True,
                preview_frame_bgr=frame if use_gl_upscale else None,
            )
            self.main_window.loading_new_media = False
        else:
            graphics_view_actions.update_graphics_view(
                self.main_window,
                pixmap,
                frame_number,
                preview_frame_bgr=frame if use_gl_upscale else None,
            )
        self.current_frame = frame
        common_widget_actions.update_gpu_memory_progressbar(self.main_window)
        self.schedule_preview_gpu_cleanup()
        graphics_view_actions.update_pipeline_profile_overlay(
            self.main_window, preview_cache
        )
        if (
            self._fit_on_single_frame_request_generation is not None
            and generation == self._fit_on_single_frame_request_generation
        ):
            self._fit_on_single_frame_request_generation = None
            QTimer.singleShot(
                0,
                lambda: layout_actions.fit_image_to_view_onchange(self.main_window),
            )

    def _start_metronome(self, target_fps: float, is_first_start: bool = True):
        """
        Unified metronome starter.
        This function configures and starts the metronome loop for all processing types.

        :param target_fps: The target FPS. Use > 9000 for max speed (recording).
        :param is_first_start: True if this is the very first start (e.g., not a new segment).
        """

        # Determine timer interval
        if target_fps <= 0:
            target_fps = 30.0  # Fallback

        if target_fps > 9000:  # Convention for "max speed"
            self.target_delay_sec = 0.005
        else:
            self.target_delay_sec = 1.0 / target_fps

        self._playback_use_wall_clock = (
            self.file_type == "video"
            and not self.recording
            and not self.is_processing_segments
            and target_fps <= 9000
            and not self._playback_benchmark_same_frame_active
        )

        # Start utility timers and emit signal
        self.gpu_memory_update_timer.start(5000)

        if is_first_start:
            self.processing_started_signal.emit()  # Emit unified signal
            # Record the time when the display *actually* starts
            self.playback_display_start_time = time.perf_counter()
            if self._playback_use_wall_clock:
                want_audio_master = (
                    self.main_window.control.get(
                        "VideoPlaybackAudioSyncPreviewToggle", False
                    )
                    and self.main_window.liveSoundButton.isChecked()
                    and not self.recording
                    and self.file_type == "video"
                    and self._audio_sync_wall_t0 > 0.0
                )
                if want_audio_master:
                    # Re-read slider so stop/play/seek cannot leave a stale anchor vs ffplay -ss.
                    anchor_ui = self._timeline_frame_from_ui()
                    anchor_processing = self._timeline_to_processing_frame(anchor_ui)
                    self._audio_sync_anchor_fn = anchor_processing
                    self._playback_clock_t0 = self._audio_sync_wall_t0
                    self._playback_clock_anchor_frame = anchor_processing
                    self._wall_clock_use_audio_file_rate = True
                    with self.state_lock:
                        self.next_frame_to_display = anchor_processing
                    print(
                        "[INFO] Preview: audio-master wall clock (target frame from ffplay timeline)."
                    )
                else:
                    self._wall_clock_use_audio_file_rate = False
                    self._playback_clock_t0 = time.perf_counter()
                    self._playback_clock_anchor_frame = (
                        self._timeline_to_processing_frame(
                            self._timeline_frame_from_ui()
                        )
                    )
                    with self.state_lock:
                        self.next_frame_to_display = self._playback_clock_anchor_frame
                    # Loading models must not count as playback time.
                    self._playback_clock_wait_first_frame = (
                        not self.main_window.liveSoundButton.isChecked()
                    )
            else:
                self._playback_clock_t0 = 0.0
                self._wall_clock_use_audio_file_rate = False

        # Start the metronome loop
        self.last_display_schedule_time_sec = time.perf_counter()
        self.heartbeat_frame_counter = 0  # Reset heartbeat counter
        self.display_next_frame()  # Start the loop

    def _ensure_precise_metronome_timer(self) -> None:
        """Lazily create the single-shot PreciseTimer used by :meth:`display_next_frame`."""
        if hasattr(self, "precise_metronome"):
            return
        from PySide6.QtCore import Qt, QTimer

        self.precise_metronome = QTimer(self)
        self.precise_metronome.setTimerType(Qt.TimerType.PreciseTimer)
        self.precise_metronome.setSingleShot(True)
        self.precise_metronome.timeout.connect(self.display_next_frame)

    def _arm_display_metronome_retry_ms(self, retry_ms: int) -> None:
        """Re-enter display soon when no frame was shown (decode/worker slightly behind)."""
        if not self.processing:
            return
        self._ensure_precise_metronome_timer()
        self.precise_metronome.start(max(1, int(retry_ms)))

    def _arm_display_metronome_after_frame_shown(self) -> None:
        """Advance the cadence clock only after a frame was actually painted."""
        if not self.processing:
            return
        self._ensure_precise_metronome_timer()
        now_sec = time.perf_counter()
        step_sec = self.target_delay_sec
        if self._preview_frame_gen_wanted():
            if self._preview_any_decouple_display_active():
                # S substeps per processed frame (same clock as linear K+1, but buffer advances once per S ticks).
                # A step lasts longer when source frames are skipped to keep up.
                step_sec *= self._playback_shown_gap / float(
                    self._smooth_decouple_steps_per_frame_effective()
                )
            else:
                k = self._get_preview_frame_gen_intermediate_count()
                step_sec /= float(k + 1)
        self.last_display_schedule_time_sec += step_sec
        if self.last_display_schedule_time_sec < now_sec:
            self.last_display_schedule_time_sec = now_sec + 0.001
        wait_time_sec = self.last_display_schedule_time_sec - now_sec
        # Recording and segment export run the metronome at ~9999 fps, so this
        # floor decides the real tick rate. At 1ms a Qt PreciseTimer raises the
        # global Windows timer resolution and wakes the GUI thread up to 1000x/s
        # for the whole job. Playback keeps the 1ms floor for smoothness.
        is_export = bool(self.recording or self.is_processing_segments)
        wait_ms = max(4 if is_export else 1, int(wait_time_sec * 1000))
        self.precise_metronome.start(wait_ms)

    def _check_preroll_and_start_playback(self):
        """
        Called by preroll_timer.
        Checks if the display buffer is full enough to start playback.
        """
        if not self.processing:
            self.preroll_timer.stop()
            return

        # If playback has already started, stop this timer and exit.
        if self.playback_started:
            self.preroll_timer.stop()
            return

        is_feeder_done = (
            not self.feeder_thread.is_alive() if self.feeder_thread else False
        )

        # Buffer filled enough, or feeder ended (short clip / EOF) — start playback
        if len(self.frames_to_display) >= self.preroll_target or is_feeder_done:
            self.preroll_timer.stop()
            self.playback_started = True
            print(
                f"[INFO] Preroll buffer ready ({len(self.frames_to_display)} frames). Starting playback components..."
            )

            # Call the dedicated playback start function
            self._start_synchronized_playback()

        else:
            # Not ready yet, keep waiting
            print(
                f"[INFO] Buffering... {len(self.frames_to_display)} / {self.preroll_target}"
            )

    def _feeder_loop(self):
        """
        This function runs in a separate thread (self.feeder_thread).
        Its only job is to read frames from the source and send them to the workers.
        """
        print(
            f"[INFO] Feeder thread started (Mode: {self.file_type}, Segments: {self.is_processing_segments})."
        )

        # Determine which feed logic to use
        try:
            if self.file_type in LIVE_STREAM_FILE_TYPES:
                self._feed_webcam()
            elif (
                self.file_type == "video"
            ):  # Handles both standard video and segment video
                self._feed_video_loop()
            else:
                print(
                    f"[ERROR] Feeder thread: Unknown mode (file_type: {self.file_type})."
                )

        except Exception as e:
            print(f"[ERROR] Unhandled exception in feeder thread: {e}")
            # Ensure processing loops terminate so the application does not hang.
            self.processing = False
            self.is_processing_segments = False
        finally:
            # Unblock the ordered detection thread so it can emit worker shutdown pills.
            self._signal_detection_pipeline_end()

        print("[INFO] Feeder thread finished.")

    def _get_target_input_height(self) -> Optional[int]:
        """
        Helper to determine the target input height if global resize is enabled.
        Returns None if resizing is disabled or invalid.
        """
        return VideoProcessor._preview_target_height_from_scan_control(
            dict(getattr(self.main_window, "control", {}) or {})
        )

    def _input_upscaler(
        self,
    ) -> Optional[Callable[[numpy.ndarray, int, int], numpy.ndarray]]:
        """How to upscale small sources, or None for the default interpolation."""
        control = getattr(self.main_window, "control", {}) or {}
        if control.get("GlobalInputResizeToggle", False) and control.get(
            "GlobalInputResizeNvidiaToggle", False
        ):
            return self._upscale_input_frame
        return None

    def _upscale_input_frame(
        self, frame_bgr: numpy.ndarray, width: int, height: int
    ) -> numpy.ndarray:
        try:
            upscaler = self.main_window.models_processor.frame_enhancers.get_nvidia_input_upscaler(
                self.input_upscaler_ready.emit
            )
            # Only exports wait for the model: the preview must not freeze meanwhile.
            if upscaler.ready or self.recording or self.is_processing_segments:
                return upscaler.upscale(frame_bgr, width, height)
            upscaler.load_in_background()
        except Exception as e:
            if not self._input_upscale_warned:
                self._input_upscale_warned = True
                print(f"[WARN] Using the default input upscaling: {e}")
        return cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_LANCZOS4)

    def _on_input_upscaler_ready(self) -> None:
        if self.file_type == "video" and self._input_upscaler() is not None:
            common_widget_actions.refresh_frame(self.main_window)

    @staticmethod
    def _preview_target_height_from_scan_control(control: dict) -> Optional[int]:
        if not control.get("GlobalInputResizeToggle", False):
            return None
        try:
            size_str = control.get("GlobalInputResizeSizeSelection", "720p")
            return int(str(size_str).replace("p", ""))
        except (TypeError, ValueError) as e:
            print(
                f"[WARN] Could not parse global input resolution, defaulting to original size. Error: {e}"
            )
            return None

    @staticmethod
    def _refresh_feeder_input_resize_cache(
        control: Mapping[str, Any],
        *,
        cached_toggle: object,
        cached_size: object,
        cached_height: Optional[int],
    ) -> tuple[object, object, Optional[int], bool]:
        """VP-19: reuse parsed height unless toggle *or* size selection changed.

        Returns ``(toggle, size, height, height_changed)``. Previously the feeder
        only invalidated on the toggle, so changing 1080p→540p during playback
        kept decoding/processing at the old size.
        """
        toggle = bool(control.get("GlobalInputResizeToggle", False))
        size = control.get("GlobalInputResizeSizeSelection", "720p")
        if toggle == bool(cached_toggle) and size == cached_size:
            return cached_toggle, cached_size, cached_height, False
        new_height = VideoProcessor._preview_target_height_from_scan_control(
            dict(control)
        )
        return toggle, size, new_height, new_height != cached_height

    @staticmethod
    def _input_downscale_needed_for_source(
        src_width: int, src_height: int, target_height: Optional[int]
    ) -> bool:
        """True when Global Input Resize would emit a smaller frame than the file."""
        if target_height is None or int(target_height) <= 0:
            return False
        if src_width <= 0 or src_height <= 0:
            return False
        out_w, out_h = VideoProcessor._scaled_dimensions_for_height(
            src_width, src_height, int(target_height)
        )
        return out_h < src_height or out_w < src_width

    @staticmethod
    def _parse_selection_height_lines(size_str: object) -> Optional[int]:
        """Parse '720p' → 720. Returns None on failure."""
        try:
            return int(str(size_str).replace("p", ""))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _record_decouple_resize_enabled(control: Mapping[str, Any]) -> bool:
        """PERF-018: record file resolution differs from pipeline output (preview) resolution."""
        return bool(control.get("GlobalInputResizeToggle")) and bool(
            control.get("RecordOutputDecoupleResizeToggle", False)
        )

    @staticmethod
    def apply_record_output_resize_decouple_to_dims(
        control: Mapping[str, Any],
        *,
        frame_height: int,
        frame_width: int,
    ) -> Tuple[int, int]:
        """
        PERF-018: after pipeline (and frame-enhancer) output size is known, optionally
        scale to the user-selected record height while preserving aspect ratio.

        Returns (height, width) for rawvideo / numpy frame, with even dimensions.
        """
        if not VideoProcessor._record_decouple_resize_enabled(control):
            return frame_height, frame_width
        if frame_height <= 0 or frame_width <= 0:
            return frame_height, frame_width
        rh = VideoProcessor._parse_selection_height_lines(
            control.get("RecordOutputResizeSizeSelection", "1080p")
        )
        if rh is None or rh < 2:
            return frame_height, frame_width
        nh = int(rh) & ~1
        nw = max(2, int(round(frame_width * (nh / float(frame_height))))) & ~1
        return nh, nw

    @staticmethod
    def resize_numpy_bgr_for_recording_stdin(
        control: Mapping[str, Any], frame: numpy.ndarray
    ) -> numpy.ndarray:
        """
        PERF-018: resize processed BGR frame to FFmpeg rawvideo -s when decouple is enabled.
        No-op when disabled or dimensions already match.
        """
        if not VideoProcessor._record_decouple_resize_enabled(control):
            return frame
        if frame.ndim != 3 or frame.shape[2] != 3:
            return frame
        fh, fw = int(frame.shape[0]), int(frame.shape[1])
        th, tw = VideoProcessor.apply_record_output_resize_decouple_to_dims(
            control, frame_height=fh, frame_width=fw
        )
        if th == fh and tw == fw:
            return frame
        out = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_LANCZOS4)
        return numpy.ascontiguousarray(out)

    def sync_feeder_ui_face_flags_from_main_window(self) -> None:
        """Call from the Qt main thread only. Updates flags read by the feeder detection fast-path."""
        mw = self.main_window
        self._feeder_ui_swap_enabled = mw.swapfacesButton.isChecked()
        self._feeder_ui_edit_enabled = mw.editFacesButton.isChecked()
        self._feeder_ui_face_compare = mw.faceCompareCheckBox.isChecked()
        self._feeder_ui_face_mask = mw.faceMaskCheckBox.isChecked()

    def clear_recognition_embedding_cache(self) -> None:
        with self._recognition_cache_lock:
            self._recognition_cache_by_frame.clear()
            self._recognition_track_last.clear()
            self._recognition_last_arcface_frame.clear()
            self._recognition_track_last_matched_frame.clear()
        self._scene_cut_hist_prev = None
        self._force_arcface_refresh_until_frame = -1
        try:
            self.main_window.models_processor.clear_gender_track_cache()
        except Exception:
            pass

    def note_track_matched_for_recognition(self, track_id: int, frame_num: int) -> None:
        """Record that this ByteTrack id had a positive target match (swap/edit path)."""
        if track_id < 0 or frame_num <= 0:
            return
        with self._recognition_cache_lock:
            self._recognition_track_last_matched_frame[int(track_id)] = int(frame_num)

    def try_matched_track_stride_reuse(
        self,
        frame_num: int,
        track_id: int,
        model: str,
        sim_type: str,
        stride_frames: int,
        *,
        max_match_age_frames: int = 48,
    ) -> numpy.ndarray | None:
        """Reuse track embedding without ArcFace when stride>1 and track matched recently.

        Unlike lazy interval (all tracks), this only applies to ``track_id`` keys present
        in ``_recognition_track_last_matched_frame`` so new/unknown faces still get a run.
        """
        if frame_num <= 0 or track_id < 0 or stride_frames <= 1:
            return None
        if int(frame_num) == int(
            getattr(self, "_force_arcface_refresh_until_frame", -2)
        ):
            return None
        with self._recognition_cache_lock:
            mf = self._recognition_track_last_matched_frame.get(track_id)
            if mf is None or frame_num - int(mf) > int(max_match_age_frames):
                return None
            tr = self._recognition_track_last.get(track_id)
            if tr is None or tr["model"] != model or tr["sim"] != sim_type:
                return None
            last_f = self._recognition_last_arcface_frame.get(track_id)
            if last_f is None:
                return numpy.asarray(tr["emb"], dtype=numpy.float32).copy()
            if frame_num - int(last_f) < int(stride_frames):
                return numpy.asarray(tr["emb"], dtype=numpy.float32).copy()
        return None

    def maybe_note_scene_cut_for_arcface(
        self,
        frame_rgb_uint8: numpy.ndarray | GpuFrame,
        frame_num: int,
        control: dict,
    ) -> None:
        """If luminance histogram jumps vs previous frame, force one fresh ArcFace pass."""
        if not bool(control.get("PerformanceSceneCutArcFaceRefreshEnableToggle", True)):
            return
        if frame_rgb_uint8 is None or math.prod(frame_rgb_uint8.shape) < 16:
            return
        try:
            thr = float(
                control.get("PerformanceSceneCutHistogramDiffDecimalSlider", 0.35)
                or 0.35
            )
        except (TypeError, ValueError):
            thr = 0.35
        try:
            # A coarse luminance histogram does not need every pixel: area-average
            # one pixel in 16 (this runs for every frame, on the CPU).
            _step = 4 if min(frame_rgb_uint8.shape[:2]) >= 256 else 1
            if isinstance(frame_rgb_uint8, GpuFrame):
                _src = frame_rgb_uint8.every(_step)
            else:
                _src = frame_rgb_uint8[::_step, ::_step]
            small = cv2.resize(_src, (32, 32), interpolation=cv2.INTER_AREA)
            gray = (
                0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
            ).astype(numpy.float32)
            hist, _ = numpy.histogram(gray.ravel(), bins=16, range=(0.0, 255.0))
            h = hist.astype(numpy.float64)
            s = float(numpy.sum(h)) + 1e-6
            h = h / s
            prev = self._scene_cut_hist_prev
            self._scene_cut_hist_prev = h.copy()
            if prev is None or prev.shape != h.shape:
                return
            diff = float(numpy.sum(numpy.abs(h - prev)))
            if diff > thr:
                self._force_arcface_refresh_until_frame = int(frame_num)
        except Exception:
            pass

    @staticmethod
    def _track_guided_roi_crop(
        frame_rgb: numpy.ndarray | GpuFrame,
        previous_faces: list[dict],
        pad_pct: float,
    ) -> tuple[numpy.ndarray | torch.Tensor | None, tuple[int, int]]:
        """Crop RGB image around union of previous bboxes; returns (crop, (x0,y0)) or (None,(0,0)).

        The crop is an HWC array, or a CHW tensor if the frame is in VRAM.
        """
        if not previous_faces or len(frame_rgb.shape) != 3 or frame_rgb.shape[2] < 3:
            return None, (0, 0)
        H, W = int(frame_rgb.shape[0]), int(frame_rgb.shape[1])
        if H < 8 or W < 8:
            return None, (0, 0)
        xs1: list[float] = []
        ys1: list[float] = []
        xs2: list[float] = []
        ys2: list[float] = []
        for ent in previous_faces:
            bb = ent.get("bbox")
            if bb is None:
                continue
            b = numpy.asarray(bb, dtype=numpy.float64).ravel()
            if b.shape[0] < 4:
                continue
            xs1.append(float(b[0]))
            ys1.append(float(b[1]))
            xs2.append(float(b[2]))
            ys2.append(float(b[3]))
        if not xs1:
            return None, (0, 0)
        x1 = max(0.0, min(xs1))
        y1 = max(0.0, min(ys1))
        x2 = min(float(W - 1), max(xs2))
        y2 = min(float(H - 1), max(ys2))
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        side = max(bw, bh)
        pad = max(4.0, side * max(0.0, float(pad_pct)) / 100.0)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        half = 0.5 * (bw + 2.0 * pad)
        half_y = 0.5 * (bh + 2.0 * pad)
        x0 = int(max(0, math.floor(cx - half)))
        y0 = int(max(0, math.floor(cy - half_y)))
        x1c = int(min(W, math.ceil(cx + half)))
        y1c = int(min(H, math.ceil(cy + half_y)))
        if x1c - x0 < 32 or y1c - y0 < 32:
            return None, (0, 0)
        if isinstance(frame_rgb, GpuFrame):
            return frame_rgb.tensor()[:, y0:y1c, x0:x1c].contiguous(), (x0, y0)
        crop = numpy.ascontiguousarray(frame_rgb[y0:y1c, x0:x1c])
        return crop, (x0, y0)

    def try_reuse_recognition_embedding(
        self,
        frame_num: int,
        face_idx: int,
        bbox: numpy.ndarray,
        kps_5: numpy.ndarray,
        model: str,
        sim_type: str,
        track_id: int = -1,
    ) -> numpy.ndarray | None:
        """Reuse embedding when geometry matches previous frame or the same ByteTrack id."""
        if frame_num <= 0:
            return None
        iou_th = _recognition_cache_env_float("VISIOMASTER_RECOG_CACHE_IOU", 0.88)
        kps_th = _recognition_cache_env_float("VISIOMASTER_RECOG_CACHE_KPS", 4.0)
        max_track_gap = int(
            _recognition_cache_env_float("VISIOMASTER_RECOG_TRACK_MAX_FRAMES", 120.0)
        )
        prev_key = (frame_num - 1, face_idx)

        with self._recognition_cache_lock:
            prev = self._recognition_cache_by_frame.get(prev_key)
            if prev is not None and prev["model"] == model and prev["sim"] == sim_type:
                if _bbox_iou_xyxy(bbox, prev["bbox"]) >= iou_th:
                    if (
                        numpy.max(
                            numpy.abs(kps_5.astype(numpy.float32) - prev["kps_5"])
                        )
                        <= kps_th
                    ):
                        return cast(
                            numpy.ndarray,
                            numpy.asarray(prev["emb"], dtype=numpy.float32),
                        )

            if track_id >= 0:
                tr = self._recognition_track_last.get(track_id)
                if tr is not None and tr["model"] == model and tr["sim"] == sim_type:
                    gap = frame_num - int(tr["frame_num"])
                    if 0 < gap <= max_track_gap:
                        if _bbox_iou_xyxy(bbox, tr["bbox"]) >= iou_th:
                            if (
                                numpy.max(
                                    numpy.abs(kps_5.astype(numpy.float32) - tr["kps_5"])
                                )
                                <= kps_th
                            ):
                                return cast(
                                    numpy.ndarray,
                                    numpy.asarray(tr["emb"], dtype=numpy.float32),
                                )
        return None

    def try_lazy_arcface_track_embedding(
        self,
        frame_num: int,
        track_id: int,
        model: str,
        sim_type: str,
        min_interval_frames: int,
    ) -> numpy.ndarray | None:
        """
        When geometry-based cache missed but ByteTrack id is stable, reuse the last
        embedding without running ArcFace until ``min_interval_frames`` have passed
        since the last *fresh* ArcFace for this track.
        """
        if frame_num <= 0 or track_id < 0 or min_interval_frames <= 1:
            return None
        if int(frame_num) == int(
            getattr(self, "_force_arcface_refresh_until_frame", -2)
        ):
            return None
        with self._recognition_cache_lock:
            tr = self._recognition_track_last.get(track_id)
            if tr is None or tr["model"] != model or tr["sim"] != sim_type:
                return None
            last_f = self._recognition_last_arcface_frame.get(track_id)
            # No fresh-ArcFace anchor yet (e.g. only geometry-cache copies with
            # counted_as_fresh_arcface=False): still reuse track embedding for swap.
            if last_f is None:
                return numpy.asarray(tr["emb"], dtype=numpy.float32).copy()
            if frame_num - int(last_f) < int(min_interval_frames):
                return numpy.asarray(tr["emb"], dtype=numpy.float32).copy()
        return None

    def get_track_last_embedding_if_any(
        self,
        track_id: int,
        model: str,
        sim_type: str,
    ) -> numpy.ndarray | None:
        """Last embedding for a ByteTrack id (matching model/sim), ignoring lazy interval.

        Used when the per-frame ArcFace cap skipped this face but the track already
        has a stored embedding — better stale identity than no swap.
        """
        if track_id < 0:
            return None
        with self._recognition_cache_lock:
            tr = self._recognition_track_last.get(track_id)
            if tr is None or tr["model"] != model or tr["sim"] != sim_type:
                return None
            return numpy.asarray(tr["emb"], dtype=numpy.float32).copy()

    def store_recognition_embedding(
        self,
        frame_num: int,
        face_idx: int,
        bbox: numpy.ndarray,
        kps_5: numpy.ndarray,
        emb: numpy.ndarray,
        model: str,
        sim_type: str,
        track_id: int = -1,
        *,
        counted_as_fresh_arcface: bool = True,
    ) -> None:
        if frame_num <= 0:
            return
        emb_c = numpy.asarray(emb, dtype=numpy.float32).copy()
        if bool(
            self.main_window.control.get(
                "PerformanceRecognitionEmbeddingsFp16Toggle", False
            )
        ):
            emb_c = emb_c.astype(numpy.float16).copy()
        row = {
            "bbox": numpy.asarray(bbox, dtype=numpy.float32).copy(),
            "kps_5": numpy.asarray(kps_5, dtype=numpy.float32).copy(),
            "emb": emb_c,
            "model": model,
            "sim": sim_type,
        }
        store_key = (frame_num, face_idx)
        with self._recognition_cache_lock:
            self._recognition_cache_by_frame[store_key] = row
            self._recognition_cache_by_frame.move_to_end(store_key)
            while len(self._recognition_cache_by_frame) > self._recognition_cache_max:
                self._recognition_cache_by_frame.popitem(last=False)

            if track_id >= 0:
                self._recognition_track_last[track_id] = {
                    "frame_num": int(frame_num),
                    "bbox": row["bbox"].copy(),
                    "kps_5": row["kps_5"].copy(),
                    "emb": emb_c.copy(),
                    "model": model,
                    "sim": sim_type,
                }
                self._recognition_track_last.move_to_end(track_id)
                while len(self._recognition_track_last) > self._recognition_track_max:
                    self._recognition_track_last.popitem(last=False)
                if counted_as_fresh_arcface:
                    self._recognition_last_arcface_frame[track_id] = int(frame_num)

    def _clear_sequential_detection_feed_state(
        self, *, reset_rr_assignments: bool = True
    ) -> None:
        """Drop ByteTrack / EMA state after a timeline jump or new playback anchor.

        :meth:`_run_sequential_detection` reuses ``last_detected_faces`` when
        ``frame_number % FaceDetectionIntervalSlider != 0``. Clear on seek
        so keypoints are not inherited from the wrong frame.

        Swap-all-by-random sticky input assignments live in the sequential
        rotate stabilizer. Seek jumps should clear them (default); pause/play,
        capture reopen at the same frame, and small audio realigns must keep
        them so the user does not get a fresh random roll on every resume.
        Press X still reshuffles via :meth:`reset_sequential_rotate_stabilizer`.
        """
        self.last_detected_faces.clear()
        self._smoothed_kps.clear()
        if reset_rr_assignments:
            self.reset_sequential_rotate_stabilizer()
        self._reset_workers_recast_driver_reference()

    def _reset_workers_recast_driver_reference(self) -> None:
        """Drop per-worker Recast driver neutral-expression refs after timeline jumps."""
        for thread in self.worker_threads:
            frame_edits = getattr(thread, "frame_edits", None)
            if frame_edits is not None:
                frame_edits.reset_recast_driver_reference()

    def reset_sequential_rotate_stabilizer(
        self, *, preserve_input_indices: set[int] | frozenset[int] | None = None
    ) -> None:
        with self._sequential_rotate_lock:
            self._sequential_rotate_stabilizer.reset(
                preserve_input_indices=preserve_input_indices
            )

    def _sequential_rotate_iou(
        self, box_a: numpy.ndarray, box_b: numpy.ndarray
    ) -> float:
        return float(
            self.main_window.models_processor.face_detectors._calculate_iou(
                box_a, box_b
            )
        )

    def _feeder_checked_input_faces(self) -> list:
        with self.state_lock:
            return checked_input_face_buttons(self.main_window)

    def compute_feeder_rr_input_indices(
        self,
        bboxes: numpy.ndarray,
        detect_track_ids: list[int],
        frame_number: int,
        frame_wh: tuple[int, int],
        local_control: dict,
    ) -> list[int] | None:
        """Assign input indices on the ordered detection thread (before pool workers)."""
        sequential_active = swap_all_match_active(local_control)
        if not sequential_active:
            return None
        if not isinstance(bboxes, numpy.ndarray) or bboxes.shape[0] == 0:
            return None
        checked = self._feeder_checked_input_faces()
        if not checked:
            return None
        det_stubs: list[dict] = []
        n = int(bboxes.shape[0])
        for i in range(n):
            tid = -1
            if detect_track_ids and i < len(detect_track_ids):
                tid = int(detect_track_ids[i])
            det_stubs.append(
                {
                    "bbox": bboxes[i],
                    "track_id": tid,
                }
            )
        with self._sequential_rotate_lock:
            self._sequential_rotate_stabilizer.apply(
                det_stubs,
                checked,
                int(frame_number),
                frame_wh,
                self._sequential_rotate_iou,
                memory_without_tracking=local_control.get(
                    "SequentialStabilizeWithoutTrackingToggle", True
                ),
                assignment_mode=swap_all_assignment_mode(local_control),
                pinned_input_indices=pinned_indices_from_checked(checked),
            )
        out = [-1] * n
        for i, stub in enumerate(det_stubs):
            slot = stub.get("_rr_input_idx", None)
            if slot is not None:
                out[i] = int(slot)
        return out

    def _sequential_detection_required(
        self,
        local_control_for_worker: dict,
        local_params_for_worker: dict | None,
    ) -> bool:
        """True if the feeder must run GPU face detection for this frame."""
        if getattr(self, "_feeder_ui_swap_enabled", False) or getattr(
            self, "_feeder_ui_edit_enabled", False
        ):
            return True
        if getattr(self, "_feeder_ui_face_compare", False) or getattr(
            self, "_feeder_ui_face_mask", False
        ):
            return True
        if local_control_for_worker.get(
            "FaceEditorEnableToggle", False
        ) or local_control_for_worker.get("FaceExpressionEnableBothToggle", False):
            return True
        if local_control_for_worker.get("VR180ModeEnableToggle", False):
            return True
        if local_params_for_worker:
            for face_params in local_params_for_worker.values():
                if not isinstance(face_params, dict):
                    continue
                if (
                    face_params.get("FaceEditorEnableToggle", False)
                    or face_params.get("FaceExpressionEnableBothToggle", False)
                    or face_params.get("AutoMouthExpressionEnableToggle", False)
                    or face_params.get("FaceMakeupEnableToggle", False)
                    or face_params.get("HairMakeupEnableToggle", False)
                    or face_params.get("EyeBrowsMakeupEnableToggle", False)
                    or face_params.get("LipsMakeupEnableToggle", False)
                ):
                    return True
        return False

    def _keep_input_on_gpu(self) -> bool:
        """True if the feeder should leave decoded frames in VRAM for the workers.

        Only when detection uploads them anyway: otherwise the queues would fill VRAM
        with frames that nothing on the GPU needs.
        """
        return (
            self.main_window.models_processor.device == "cuda"
            and not _env_flag("VISIOMASTER_DISABLE_GPU_INPUT")
            and not self.feeder_control.get("VR180ModeEnableToggle", False)
            and self._sequential_detection_required(
                cast(dict, self.feeder_control), cast(dict, self.feeder_parameters)
            )
        )

    def _detection_key(self, frame_shape, control: dict) -> tuple:
        return (
            self.media_path,
            self.media_rotation,
            tuple(frame_shape[:2]),
            *(control.get(name) for name in _DETECTION_CONTROLS),
        )

    def _remember_playback_detection(
        self, frame_number: int, frame_shape, control: dict, detection: tuple
    ) -> None:
        """Keep the faces of a played frame, to show the same ones when it is paused.

        Only for the settings where they depend on the frames played before.
        """
        if self.file_type != "video" or not (
            control.get("KPSSmoothingEnableToggle", True)
            or int(control.get("FaceDetectionIntervalSlider", 1)) > 1
        ):
            return
        bboxes, kpss_5, *_, track_ids = detection
        # No track ids at all: detection was not needed, so nothing was searched.
        if bboxes is None or kpss_5 is None or track_ids is None:
            return
        entry = (self._detection_key(frame_shape, control), copy.deepcopy(detection))
        with self._playback_detections_lock:
            self._playback_detections[frame_number] = entry
            self._playback_detections.move_to_end(frame_number)
            while len(self._playback_detections) > _PLAYBACK_DETECTIONS_MAX:
                self._playback_detections.popitem(last=False)

    def detection_from_playback(
        self, frame_number: int, frame_shape, control: dict, *, needs_203: bool
    ) -> tuple | None:
        """Faces that playback used in this frame, or None to detect them again."""
        # A recording must not start from the faces of an earlier playback, and
        # with manual rotation these faces do not match the rotated image.
        if (
            self.file_type != "video"
            or self.is_processing_segments
            or control.get("ManualRotationEnableToggle", False)
        ):
            return None
        with self._playback_detections_lock:
            key, detection = self._playback_detections.get(frame_number, (None, None))
        if detection is None or key != self._detection_key(frame_shape, control):
            return None
        if needs_203 and detection[3] is None:
            return None
        return copy.deepcopy(detection)

    def _run_sequential_detection(
        self,
        frame_rgb: numpy.ndarray | GpuFrame,
        local_control_for_worker: dict,
        local_params_for_worker: dict | None = None,
        frame_tensor: torch.Tensor | None = None,
        *,
        frame_number: int = 0,
        force_detection: bool = False,
        detector_control_override: dict | None = None,
    ):
        """
        Runs face detection in strict frame order (feeder decode thread enqueues;
        detection pipeline thread consumes) for ByteTrack + EMA.
        Includes a rigorous Sanitization Shield to prevent dtype('O') crashes.
        """
        # VR180 requires specialized spherical detection in the FrameWorker, skip sequential here.
        if local_control_for_worker.get("VR180ModeEnableToggle", False):
            return None, None, None, None, None, None

        if not force_detection and not self._sequential_detection_required(
            local_control_for_worker, local_params_for_worker
        ):
            self.last_detected_faces = []
            return (
                numpy.empty((0, 4), dtype=numpy.float32),
                numpy.empty((0, 5, 2), dtype=numpy.float32),
                numpy.empty((0, 68, 2), dtype=numpy.float32),
                numpy.empty((0, 203, 2), dtype=numpy.float32),
                None,
                None,
            )

        # Align this thread's CUDA ordinal with Primary GPU **before** optional feeder
        # stream creation — otherwise ``torch.cuda.Stream()`` binds to device 0 while ORT
        # runs on GPU 1 (cudnnAddTensor / Conv failures on non-primary GPUs).
        _mp_det = self.main_window.models_processor
        if _mp_det.device == "cuda" and torch.cuda.is_available():
            _mp_det._sync_torch_cuda_device()

        # Only wrap detection in a dedicated CUDA stream when the user enables
        # "Separate CUDA streams". Otherwise torch.cuda.stream(current_stream()) was a
        # no-op that still added per-frame context overhead on the feeder hot path.
        use_sep = dict(getattr(self.main_window, "control", {}) or {}).get(
            "PipelineSeparateCudaStreamsToggle", False
        )
        if (
            use_sep
            and torch.cuda.is_available()
            and str(self.main_window.models_processor.device).startswith("cuda")
        ):
            if self._feeder_cuda_stream is None:
                self._feeder_cuda_stream = torch.cuda.Stream()
            stream_context = torch.cuda.stream(self._feeder_cuda_stream)
        else:
            stream_context = contextlib.nullcontext()

        feeder_chw_uint8_for_worker: torch.Tensor | None = None
        detect_track_ids: list[int] = []
        with nvtx_range("VisoMaster/feeder/detect"), stream_context:
            use_landmark = local_control_for_worker.get("LandmarkDetectToggle", True)
            landmark_mode = local_control_for_worker.get(
                "LandmarkDetectModelSelection", "203"
            )
            from_points = local_control_for_worker.get("DetectFromPointsToggle", False)

            # Check if LivePortrait features are enabled (they strictly require 203 landmarks)
            _efb = getattr(self.main_window, "editFacesButton", None)
            master_edit_button = (
                bool(_efb.isChecked())
                if _efb is not None and hasattr(_efb, "isChecked")
                else False
            )

            requires_203 = False
            if local_params_for_worker:
                from collections.abc import Mapping

                for face_id, face_params in local_params_for_worker.items():
                    if isinstance(face_params, Mapping):
                        is_face_editor_active = master_edit_button and face_params.get(
                            "FaceEditorEnableToggle", False
                        )
                        is_expression_active = face_params.get(
                            "FaceExpressionEnableBothToggle", False
                        )
                        is_auto_mouth_active = face_params.get(
                            "AutoMouthExpressionEnableToggle", False
                        )
                        is_makeup_active = master_edit_button and (
                            face_params.get("FaceMakeupEnableToggle", False)
                            or face_params.get("HairMakeupEnableToggle", False)
                            or face_params.get("EyeBrowsMakeupEnableToggle", False)
                            or face_params.get("LipsMakeupEnableToggle", False)
                        )

                        if (
                            is_face_editor_active
                            or is_expression_active
                            or is_auto_mouth_active
                            or is_makeup_active
                        ):
                            requires_203 = True
                            break

            # DO NOT override user choice! We preserve use_landmark and landmark_mode.

            detection_interval = int(
                local_control_for_worker.get("FaceDetectionIntervalSlider", 1)
            )
            previous_faces_arg = None

            if len(self.last_detected_faces) > 0 and not self.frame_reaches_multiple(
                frame_number, detection_interval
            ):
                previous_faces_arg = self.last_detected_faces
            # Must use cuda:N (primary GPU), not bare "cuda" — otherwise PyTorch defaults to cuda:0
            # and Task Manager shows compute on GPU 0 while GPU 1 is selected in settings.
            _mp_dev = self.main_window.models_processor
            device = (
                _mp_dev.get_effective_torch_device()
                if _mp_dev.device == "cuda"
                else _mp_dev.device
            )

            if frame_tensor is None and isinstance(frame_rgb, GpuFrame):
                frame_tensor = frame_rgb.tensor()
            owns_frame_tensor = frame_tensor is None
            if frame_tensor is None:
                full_frame_tensor = misc_helpers.rgb_hwc_uint8_numpy_to_torch_chw(
                    frame_rgb, device
                )
            else:
                full_frame_tensor = frame_tensor
                # Caller may have uploaded on default CUDA device (0) before this thread
                # synced to Primary GPU — ORT inputs must match session ``device_id``.
                _mp_ft = self.main_window.models_processor
                if (
                    full_frame_tensor.device.type == "cuda"
                    and device == "cuda"
                    and torch.cuda.is_available()
                ):
                    want_idx = int(_mp_ft._primary_cuda_device_ordinal())
                    cur_idx = full_frame_tensor.device.index
                    if cur_idx is None or int(cur_idx) != want_idx:
                        full_frame_tensor = full_frame_tensor.to(
                            torch.device(f"cuda:{want_idx}"),
                            non_blocking=False,
                        )

            det_tensor = full_frame_tensor
            roi_x = 0
            roi_y = 0
            prev_for_detect = previous_faces_arg
            use_roi = (
                bool(
                    local_control_for_worker.get(
                        "PerformanceDetectTrackRoiEnableToggle", False
                    )
                )
                and previous_faces_arg is not None
                and len(previous_faces_arg) > 0
                and str(
                    local_control_for_worker.get("DetectorModelSelection", "RetinaFace")
                )
                == "RetinaFace"
                and not from_points
            )
            if use_roi:
                try:
                    pad_pct = float(
                        local_control_for_worker.get(
                            "PerformanceDetectTrackRoiPadPercentSlider", 55
                        )
                    )
                except (TypeError, ValueError):
                    pad_pct = 55.0
                crop, (roi_x, roi_y) = self._track_guided_roi_crop(
                    frame_rgb, previous_faces_arg, pad_pct
                )
                if isinstance(crop, torch.Tensor):
                    det_tensor = crop.to(device)
                    prev_for_detect = None
                elif crop is not None and crop.size > 0:
                    det_tensor = misc_helpers.rgb_hwc_uint8_numpy_to_torch_chw(
                        crop, device
                    )
                    prev_for_detect = None

            def _offset_det_geometry(
                bb: numpy.ndarray,
                k5: numpy.ndarray | None,
                kd: numpy.ndarray | None,
                ox: float,
                oy: float,
            ) -> tuple[numpy.ndarray, numpy.ndarray | None, numpy.ndarray | None]:
                if ox == 0.0 and oy == 0.0:
                    return bb, k5, kd
                if bb is not None and getattr(bb, "size", 0) > 0:
                    bb = numpy.asarray(bb, dtype=numpy.float32).copy()
                    bb[:, [0, 2]] += ox
                    bb[:, [1, 3]] += oy
                if k5 is not None and getattr(k5, "size", 0) > 0:
                    k5 = numpy.asarray(k5, dtype=numpy.float32).copy()
                    k5[:, :, 0] += ox
                    k5[:, :, 1] += oy
                if kd is not None and getattr(kd, "size", 0) > 0:
                    kd = numpy.asarray(kd, dtype=numpy.float32).copy()
                    kd[:, :, 0] += ox
                    kd[:, :, 1] += oy
                return bb, k5, kd

            # 1. Primary Detection (respecting User's UI choice)
            bboxes, kpss_5, kpss = self.main_window.models_processor.run_detect(
                det_tensor,
                local_control_for_worker.get("DetectorModelSelection", "RetinaFace"),
                max_num=int(local_control_for_worker.get("MaxFacesToDetectSlider", 20)),
                score=local_control_for_worker.get("DetectorScoreSlider", 50) / 100.0,
                input_size=misc_helpers.detector_input_size_from_control(
                    local_control_for_worker
                ),
                use_landmark_detection=use_landmark,
                landmark_detect_mode=landmark_mode,
                landmark_score=local_control_for_worker.get(
                    "LandmarkDetectScoreSlider", 50
                )
                / 100.0,
                from_points=from_points,
                rotation_angles=[0]
                if not local_control_for_worker.get("AutoRotationToggle", False)
                else [0, 90, 180, 270],
                use_mean_eyes=local_control_for_worker.get(
                    "LandmarkMeanEyesToggle", False
                ),
                previous_detections=prev_for_detect,
                out_track_ids=detect_track_ids,
                control_override=detector_control_override,
            )
            bboxes, kpss_5, kpss = _offset_det_geometry(
                bboxes,
                kpss_5,
                kpss,
                float(roi_x),
                float(roi_y),
            )
            # When we allocated the CHW tensor here, hand it to the worker to skip a second
            # host→device copy of the same frame (feeder already uploaded for run_detect).
            feeder_chw_uint8_for_worker = (
                full_frame_tensor if owns_frame_tensor else None
            )

            # 2. Smart Double-Scan for 203 points
            kpss_203 = None
            if requires_203:
                if use_landmark and landmark_mode == "203":
                    # OPTIMIZATION: User already selected 203. Duplicate reference. Zero CUDA cost.
                    kpss_203 = kpss
                else:
                    # Landmark-only second pass on pass-1 boxes (no second RetinaFace/YOLO).
                    # MuseTalk forces UI mode 68 while LP/editor still need 203 — the old
                    # full run_detect(…, landmark=203) re-paid detector + alignment matching.
                    if isinstance(bboxes, numpy.ndarray) and bboxes.shape[0] > 0:
                        aligned_kpss_203 = numpy.zeros(
                            (bboxes.shape[0], 203, 2), dtype=numpy.float32
                        )
                        use_mean_eyes = bool(
                            local_control_for_worker.get(
                                "LandmarkMeanEyesToggle", False
                            )
                        )
                        for i, box in enumerate(bboxes):
                            kps5_i = None
                            if (
                                isinstance(kpss_5, numpy.ndarray)
                                and kpss_5.shape[0] > i
                            ):
                                kps5_i = kpss_5[i]
                            _, lm_203, _ = (
                                self.main_window.models_processor.run_detect_landmark(
                                    full_frame_tensor,
                                    box,
                                    kps5_i,
                                    detect_mode="203",
                                    score=0.5,
                                    from_points=kps5_i is not None,
                                    use_mean_eyes=use_mean_eyes,
                                )
                            )
                            if (
                                isinstance(lm_203, numpy.ndarray)
                                and lm_203.ndim == 2
                                and lm_203.shape[0] == 203
                            ):
                                aligned_kpss_203[i] = lm_203
                        kpss_203 = aligned_kpss_203
                    else:
                        kpss_203 = numpy.empty((0, 203, 2), dtype=numpy.float32)

            # When no feature set requires_203, the feeder skipped filling kpss_203 even if the
            # primary run_detect already returned 203 landmarks (LandmarkDetectModelSelection).
            # Workers need kpss_203 for swap_core kps_all_crop / LivePortrait; without it they
            # fall back to extra landmark runs and spam warnings.
            if (
                kpss_203 is None
                and use_landmark
                and str(landmark_mode) == "203"
                and isinstance(kpss, numpy.ndarray)
                and kpss.ndim == 3
                and kpss.shape[0] > 0
                and kpss.shape[1] == 203
                and isinstance(bboxes, numpy.ndarray)
                and bboxes.shape[0] == kpss.shape[0]
            ):
                kpss_203 = kpss

            # Free up VRAM immediately since the tensor is no longer needed in this thread
            if owns_frame_tensor:
                del full_frame_tensor

            # ORT/TensorRT + copy_outputs_to_cpu() already finish GPU work before numpy exists.
            # An extra stream sync here blocks the feeder every frame (~0.5–3ms) and limits
            # overlap with workers. Enable only for debugging: VISIOMASTER_FEEDER_POST_DETECT_SYNC=1
            if os.environ.get(
                "VISIOMASTER_FEEDER_POST_DETECT_SYNC", ""
            ).strip().lower() in ("1", "true", "yes", "on"):
                if torch.cuda.is_available() and str(
                    self.main_window.models_processor.device
                ).startswith("cuda"):
                    cuda_sync.blocking_stream_sync()

        # TensorRT and ONNX reuse memory buffers for maximum performance.
        # If we do not copy these arrays, the feeder thread will overwrite the memory
        # of the frames waiting in the queue, causing erratic swap loss!
        if isinstance(bboxes, numpy.ndarray):
            bboxes = bboxes.copy()
        if isinstance(kpss_5, numpy.ndarray):
            kpss_5 = kpss_5.copy()
        if isinstance(kpss, numpy.ndarray):
            kpss = kpss.copy()
        if isinstance(kpss_203, numpy.ndarray):
            kpss_203 = kpss_203.copy()

        # Ensure 'bboxes' and keypoints are strictly valid float32 arrays and not 'object'.
        if isinstance(bboxes, numpy.ndarray):
            if bboxes.dtype == object:
                try:
                    bboxes = bboxes.astype(numpy.float32)
                except Exception:
                    # If conversion fails (ragged array), purge the corrupted detections
                    bboxes = numpy.empty((0, 4), dtype=numpy.float32)

            # Filter out NaNs, Infs, and validate shape integrity
            if bboxes.size > 0 and bboxes.ndim == 2 and bboxes.shape[1] == 4:
                valid_mask = numpy.isfinite(bboxes).all(axis=1)

                # If there are any corrupted rows, filter them across all arrays
                if not valid_mask.all():
                    bboxes = bboxes[valid_mask]
                    # Safely align kpss_5 if dimensions match
                    if isinstance(kpss_5, numpy.ndarray) and kpss_5.shape[0] == len(
                        valid_mask
                    ):
                        kpss_5 = kpss_5[valid_mask]
                    # Safely align dense kpss if dimensions match
                    if isinstance(kpss, numpy.ndarray) and kpss.shape[0] == len(
                        valid_mask
                    ):
                        kpss = kpss[valid_mask]
                    if len(detect_track_ids) == int(valid_mask.shape[0]):
                        detect_track_ids[:] = [
                            detect_track_ids[i]
                            for i in range(int(valid_mask.shape[0]))
                            if bool(valid_mask[i])
                        ]
                    # Safely align dense kpss_203 if dimensions match
                    if isinstance(kpss_203, numpy.ndarray) and kpss_203.shape[0] == len(
                        valid_mask
                    ):
                        kpss_203 = kpss_203[valid_mask]
            else:
                bboxes = numpy.empty((0, 4), dtype=numpy.float32)
        else:
            bboxes = numpy.empty((0, 4), dtype=numpy.float32)
        if len(detect_track_ids) != int(bboxes.shape[0]):
            detect_track_ids.clear()
        # If the sanitization purged the bboxes, we MUST purge the keypoints too.
        # Otherwise, the FrameWorker receives mismatched arrays and skips the face.
        if bboxes.shape[0] == 0:
            if isinstance(kpss_5, numpy.ndarray):
                kpss_5 = numpy.empty((0, 5, 2), dtype=numpy.float32)
            if isinstance(kpss, numpy.ndarray):
                kpss = numpy.empty((0, 68, 2), dtype=numpy.float32)  # Fallback shape
            if isinstance(kpss_203, numpy.ndarray):
                kpss_203 = numpy.empty((0, 203, 2), dtype=numpy.float32)

        # Get toggle value to enable smoothing
        is_smoothing_enabled = local_control_for_worker.get(
            "KPSSmoothingEnableToggle", True
        )

        # 3. Apply Sequential EMA smoothing perfectly in order
        if is_smoothing_enabled:
            img_h_for_kps, img_w_for_kps = frame_rgb.shape[0], frame_rgb.shape[1]

            if isinstance(kpss_5, numpy.ndarray) and kpss_5.shape[0] > 0:
                kpss_5 = kpss_5.copy()
                n_faces = kpss_5.shape[0]
                new_smoothed_kps = {}
                new_smoothed_dense_kps = {}
                new_smoothed_dense_kps_203 = {}

                valid_kpss = cast(numpy.ndarray, kpss)
                valid_kpss_203 = cast(numpy.ndarray, kpss_203)

                dense_kps_count = (
                    int(kpss.shape[0])
                    if isinstance(kpss, numpy.ndarray)
                    and kpss.ndim == 3
                    and int(kpss.shape[1]) == 68
                    else 0
                )
                has_dense_kps = dense_kps_count > 0
                if has_dense_kps and dense_kps_count != int(n_faces):
                    print(
                        f"[WARN] Dense KPS count mismatch on frame {frame_number}: "
                        f"kpss_5={n_faces}, dense_kps={dense_kps_count}. "
                        "Skipping dense smoothing for missing faces."
                    )
                    has_dense_kps = False
                    dense_kps_count = 0

                dense_kps_203_count = (
                    int(kpss_203.shape[0])
                    if isinstance(kpss_203, numpy.ndarray)
                    and kpss_203.ndim == 3
                    and int(kpss_203.shape[1]) == 203
                    else 0
                )
                has_dense_kps_203 = dense_kps_203_count > 0
                if has_dense_kps_203 and dense_kps_203_count != int(n_faces):
                    print(
                        f"[WARN] Dense KPS_203 count mismatch on frame {frame_number}: "
                        f"kpss_5={n_faces}, dense_kps_203={dense_kps_203_count}. "
                        "Skipping dense 203 smoothing for missing faces."
                    )
                    has_dense_kps_203 = False
                    dense_kps_203_count = 0

                if has_dense_kps:
                    valid_kpss = valid_kpss.copy()
                    kpss = valid_kpss

                if has_dense_kps_203:
                    valid_kpss_203 = valid_kpss_203.copy()
                    kpss_203 = valid_kpss_203

                for _i in range(n_faces):
                    _raw = kpss_5[_i]
                    dense_kps_available = has_dense_kps and _i < dense_kps_count
                    dense_kps_203_available = (
                        has_dense_kps_203 and _i < dense_kps_203_count
                    )

                    if (
                        _raw is None
                        or _raw.size == 0
                        or numpy.any(numpy.isnan(_raw))
                        or numpy.any(numpy.isinf(_raw))
                    ):
                        continue
                    if (
                        numpy.any(_raw[:, 0] < 0)
                        or numpy.any(_raw[:, 0] >= img_w_for_kps)
                        or numpy.any(_raw[:, 1] < 0)
                        or numpy.any(_raw[:, 1] >= img_h_for_kps)
                    ):
                        continue

                    _centroid_raw = numpy.mean(_raw, axis=0)
                    _best_match_key = None
                    _min_dist = float("inf")

                    # Calculate adaptive threshold based on face dimensions
                    # Using 40% of the largest face dimension ensures scale-invariance.
                    _face_w = bboxes[_i][2] - bboxes[_i][0]
                    _face_h = bboxes[_i][3] - bboxes[_i][1]
                    _adaptive_threshold = max(30.0, max(_face_w, _face_h) * 0.4)

                    # Match current face to previous faces spatially
                    for _k, _prev_kps in self._smoothed_kps.items():
                        _centroid_prev = numpy.mean(_prev_kps, axis=0)
                        _dist = numpy.linalg.norm(_centroid_raw - _centroid_prev)

                        # Use the dynamic threshold instead of the hardcoded 50.0
                        if _dist < _adaptive_threshold and _dist < _min_dist:
                            _min_dist = float(_dist)
                            _best_match_key = _k

                    if _best_match_key is not None:
                        # Adaptive Alpha (Smart EMA) using slider value
                        base_alpha = (
                            local_control_for_worker.get("KPSEmaAlphaSlider", 35)
                            / 100.0
                        )

                        movement_factor = min(1.0, _min_dist / 15.0)
                        dynamic_alpha = base_alpha + movement_factor * (
                            1.0 - base_alpha
                        )

                        # Smoothing on KPS 5
                        new_smoothed_kps[_i] = (
                            dynamic_alpha * _raw
                            + (1.0 - dynamic_alpha)
                            * self._smoothed_kps[_best_match_key]
                        )
                        del self._smoothed_kps[_best_match_key]

                        # Smoothing on Dense KPS
                        if dense_kps_available:
                            if _best_match_key in self._smoothed_dense_kps:
                                new_smoothed_dense_kps[_i] = (
                                    dynamic_alpha * valid_kpss[_i]
                                    + (1.0 - dynamic_alpha)
                                    * self._smoothed_dense_kps[_best_match_key]
                                )
                                del self._smoothed_dense_kps[_best_match_key]
                            else:
                                new_smoothed_dense_kps[_i] = valid_kpss[_i].copy()

                        # Smoothing on Dense KPS 203
                        if has_dense_kps_203:
                            if dense_kps_203_available:
                                # Check if landmarks are valid (not just the initialized zeros)
                                is_valid_203 = not numpy.all(valid_kpss_203[_i] == 0)

                                if is_valid_203:
                                    if _best_match_key in self._smoothed_dense_kps_203:
                                        new_smoothed_dense_kps_203[_i] = (
                                            dynamic_alpha * valid_kpss_203[_i]
                                            + (1.0 - dynamic_alpha)
                                            * self._smoothed_dense_kps_203[
                                                _best_match_key
                                            ]
                                        )
                                        del self._smoothed_dense_kps_203[
                                            _best_match_key
                                        ]
                                    else:
                                        new_smoothed_dense_kps_203[_i] = valid_kpss_203[
                                            _i
                                        ].copy()
                                else:
                                    # Pass 2 missed the face. Use last known landmarks to prevent jumping to (0,0)
                                    if _best_match_key in self._smoothed_dense_kps_203:
                                        new_smoothed_dense_kps_203[_i] = (
                                            self._smoothed_dense_kps_203[
                                                _best_match_key
                                            ].copy()
                                        )
                                        valid_kpss_203[_i] = new_smoothed_dense_kps_203[
                                            _i
                                        ]  # Overwrite zeros for downstream

                    else:
                        new_smoothed_kps[_i] = _raw.copy()
                        if dense_kps_available:
                            new_smoothed_dense_kps[_i] = valid_kpss[_i].copy()
                        if has_dense_kps_203:
                            if dense_kps_203_available:
                                new_smoothed_dense_kps_203[_i] = valid_kpss_203[
                                    _i
                                ].copy()

                    kpss_5[_i] = new_smoothed_kps[_i]
                    if dense_kps_available:
                        valid_kpss[_i] = new_smoothed_dense_kps[_i]
                    if has_dense_kps_203:
                        if dense_kps_203_available:
                            valid_kpss_203[_i] = new_smoothed_dense_kps_203[_i]

                self._smoothed_kps = new_smoothed_kps
                self._smoothed_dense_kps = new_smoothed_dense_kps
                self._smoothed_dense_kps_203 = new_smoothed_dense_kps_203
        else:
            # Safe Clear if disabled
            self._smoothed_kps.clear()
            self._smoothed_dense_kps.clear()
            self._smoothed_dense_kps_203.clear()

        # 2. Update tracking state for the next sequential frame (after EMA): bbox + kps so
        # FaceDetectionInterval skip frames can reuse landmarks via FaceDetectors.track_faces
        # when ByteTrack is off (avoids AttributeError / dead detection thread).
        detected_for_state: list[dict] = []
        if (
            bboxes.shape[0] > 0
            and isinstance(kpss_5, numpy.ndarray)
            and kpss_5.shape[0] == len(bboxes)
        ):
            for i in range(len(bboxes)):
                ent: dict = {
                    "bbox": numpy.asarray(bboxes[i], dtype=numpy.float32).copy(),
                    "score": 1.0,
                    "kps_5": numpy.asarray(kpss_5[i], dtype=numpy.float32).copy(),
                }
                if isinstance(kpss, numpy.ndarray) and i < kpss.shape[0]:
                    try:
                        ent["kps_dense"] = numpy.asarray(kpss[i]).copy()
                    except (TypeError, ValueError):
                        pass
                if isinstance(kpss_203, numpy.ndarray) and i < kpss_203.shape[0]:
                    ent["kps_203"] = numpy.asarray(
                        kpss_203[i], dtype=numpy.float32
                    ).copy()
                detected_for_state.append(ent)
        self.last_detected_faces = detected_for_state

        return (
            bboxes,
            kpss_5,
            kpss,
            kpss_203,
            feeder_chw_uint8_for_worker,
            detect_track_ids,
        )

    def _clear_frame_and_raw_queues(self) -> None:
        """Drop pending decode and worker tasks (used on seek / pipeline reset)."""
        for q in (self.frame_queue,):
            try:
                with q.mutex:
                    while len(q.queue) > 0:
                        item = q.queue.popleft()
                        del item
                    q.queue.clear()
                    q.not_full.notify_all()
                    q.all_tasks_done.notify_all()
            except Exception:
                pass
        rq = self._raw_frame_queue
        if rq is not None:
            with rq.mutex:
                while len(rq.queue) > 0:
                    item = rq.queue.popleft()
                    del item
                rq.queue.clear()
                rq.not_full.notify_all()

    def _drain_raw_frame_queue(self) -> int:
        """Drop raw detect tasks not yet consumed by the detection pipeline thread."""
        rq = self._raw_frame_queue
        if rq is None:
            return 0
        dropped = 0
        while True:
            try:
                rq.get_nowait()
                dropped += 1
            except queue.Empty:
                break
        return dropped

    def _prepare_detection_pipeline_join(self) -> int:
        """Drop stale raw frames and signal shutdown so the detect thread can exit promptly."""
        dropped = self._drain_raw_frame_queue()
        self._signal_detection_pipeline_end()
        return dropped

    def _signal_detection_pipeline_end(self) -> None:
        """Unblock the detection thread after the decode feeder exits (sentinel)."""
        t = self._detection_pipeline_thread
        rq = self._raw_frame_queue
        if rq is None or t is None or not t.is_alive():
            return
        try:
            rq.put_nowait(None)
        except queue.Full:
            try:
                rq.put(None, timeout=8.0)
            except Exception:
                pass

    def _start_detection_pipeline_thread(self) -> None:
        """Runs ordered GPU detection off the decode path so workers can swap in parallel."""
        rq = self._raw_frame_queue
        if rq is None:
            print(
                "[WARN] _raw_frame_queue missing; call _rebuild_frame_queue_from_control first."
            )
            return
        if (
            self._detection_pipeline_thread
            and self._detection_pipeline_thread.is_alive()
        ):
            print(
                "[WARN] Detection pipeline thread already running; not starting another."
            )
            return
        self._detection_pipeline_thread = threading.Thread(
            target=self._detection_pipeline_loop,
            daemon=True,
            name="VisoMaster-DetectPipeline",
        )
        self._detection_pipeline_thread.start()

    def _join_detection_pipeline_thread(self, timeout: float = 5.0) -> None:
        t = self._detection_pipeline_thread
        if t is not None and t.is_alive():
            dropped = self._prepare_detection_pipeline_join()
            if dropped and _env_flag("VISIOMASTER_LIVE_DROP_LOG"):
                print(
                    f"[INFO] Detection shutdown: dropped {dropped} pending raw frame(s).",
                    flush=True,
                )
            t.join(timeout=timeout)
            if t.is_alive():
                print(
                    f"[WARN] Detection pipeline thread did not finish within {timeout}s.",
                    flush=True,
                )
        self._detection_pipeline_thread = None

    def _detection_pipeline_loop(self) -> None:
        """Ordered detect → ``frame_queue``; decode thread feeds ``_raw_frame_queue``."""
        print("[INFO] Detection pipeline thread started.", flush=True)
        rq = self._raw_frame_queue
        if rq is None:
            return
        while True:
            raw = rq.get()
            if raw is None:
                break
            (
                logical_fn,
                display_fn,
                frame_rgb,
                local_params,
                local_control,
                perf_pre,
                perf_on,
                perf_role,
            ) = raw
            feeder_perf: dict[str, float] | None = None
            if perf_on and isinstance(perf_pre, dict):
                feeder_perf = {k: float(v) for k, v in perf_pre.items()}
            _sync_det = (
                perf_on
                and str(self.main_window.models_processor.device).startswith("cuda")
                and torch.cuda.is_available()
                and (
                    _env_flag("VISIOMASTER_PERF_STAGES")
                    or bool(
                        self.main_window.control.get(
                            "PipelineProfileGpuSyncToggle", False
                        )
                    )
                )
            )
            _t_seq = time.perf_counter() if perf_on else 0.0
            with step_times.part("track", TRACKING):
                (
                    bboxes,
                    kpss_5,
                    kpss,
                    kpss_203,
                    feeder_chw_uint8,
                    detect_track_ids,
                ) = self._run_sequential_detection(
                    frame_rgb,
                    local_control,
                    local_params,
                    frame_number=int(logical_fn),
                )
            if perf_on:
                if _sync_det:
                    torch.cuda.synchronize()
                _det_ms = (time.perf_counter() - _t_seq) * 1000.0
                if feeder_perf is not None:
                    feeder_perf["sequential_detect_ms"] = _det_ms
                if _env_flag("VISIOMASTER_PERF_STAGES"):
                    if perf_role == "live" and feeder_perf is not None:
                        parts = " ".join(
                            f"{k}={feeder_perf[k]:.2f}" for k in sorted(feeder_perf)
                        )
                        print(
                            f"[PERF-STAGES] frame=live role=detect_pipeline {parts}",
                            flush=True,
                        )
                    elif feeder_perf is not None:
                        print(
                            f"[PERF-STAGES] frame={display_fn} role=detect_pipeline "
                            f"read_frame_ms={feeder_perf.get('read_frame_ms', 0):.2f} "
                            f"feeder_state_ms={feeder_perf.get('feeder_state_ms', 0):.2f} "
                            f"rgb_pack_ms={feeder_perf.get('rgb_pack_ms', 0):.2f} "
                            f"sequential_detect_ms={_det_ms:.2f}",
                            flush=True,
                        )
                    else:
                        print(
                            f"[PERF-STAGES] frame={display_fn} role=detect_pipeline "
                            f"sequential_detect_ms={_det_ms:.2f}",
                            flush=True,
                        )

            self._remember_playback_detection(
                display_fn,
                frame_rgb.shape,
                local_control,
                (bboxes, kpss_5, kpss, kpss_203, detect_track_ids),
            )

            _fh, _fw = int(frame_rgb.shape[0]), int(frame_rgb.shape[1])
            rr_input_indices = self.compute_feeder_rr_input_indices(
                bboxes,
                detect_track_ids,
                int(logical_fn),
                (_fw, _fh),
                local_control,
            )
            task = (
                display_fn,
                frame_rgb,
                local_params,
                local_control,
                bboxes,
                kpss_5,
                kpss,
                kpss_203,
                feeder_perf,
                feeder_chw_uint8,
                detect_track_ids,
                rr_input_indices,
            )
            if not self._detection_put_task_or_abort(task):
                print(
                    "[INFO] Detection pipeline thread aborting (stop requested).",
                    flush=True,
                )
                return

        if self.processing or self.is_processing_segments:
            for _ in range(len(self.worker_threads)):
                try:
                    self.frame_queue.put(None, timeout=30.0)
                except Exception:
                    break
        print("[INFO] Detection pipeline thread finished.", flush=True)

    def _detection_put_task_or_abort(self, task: tuple) -> bool:
        """Enqueue a detection result, bailing out if a stop lands while the queue is full.

        A plain blocking ``put`` deadlocks on stop: the workers are already signalled and
        no longer drain ``frame_queue``, so the join times out and leaves a zombie thread
        that would block the next playback session.
        """
        # Before the put: a worker may take the task at once.
        self.hair_mask_smoother.submit(task[0])
        while True:
            try:
                self.frame_queue.put(task, timeout=0.1)
                return True
            except queue.Full:
                if not (self.processing or self.is_processing_segments):
                    return False

    def _overlay_playback_live_control_keys(self, local_control: dict) -> None:
        """Actualiza claves de UI que deben reflejarse al vuelo durante el vídeo."""
        mw = self.main_window.control
        for key in _FEEDER_PLAYBACK_LIVE_CONTROL_KEYS:
            if key in mw:
                local_control[key] = mw[key]

    def _feed_video_loop(self):
        """
        Unified feeder logic for standard video playback AND segment recording.
        Reads frames as long as processing is active and within the limits.
        Now supports skipping unreadable or manually dropped frames instead of stopping.
        """

        # Determine the mode at startup
        is_segment_mode = self.is_processing_segments

        # The feeder's state is initialized in process_video()
        # We just need to track the last marker
        last_marker_data = None

        # Determine the stop condition (control variable)
        def stop_flag_check():
            return self.is_processing_segments if is_segment_mode else self.processing

        print(
            f"[INFO] Feeder: Starting video loop (Mode: {'Segment' if is_segment_mode else 'Standard'})."
        )

        # Reset skip tracking at start
        self.consecutive_read_errors = 0
        self.skipped_frames.clear()
        self.total_skipped_frames = 0
        self.manual_dropped_skip_count = 0
        self.read_error_skip_count = 0

        # VP-19: Cache target input height outside the loop; invalidate on toggle *or* size.
        cached_resize_toggle = self.main_window.control.get(
            "GlobalInputResizeToggle", False
        )
        cached_resize_size = self.main_window.control.get(
            "GlobalInputResizeSizeSelection", "720p"
        )
        cached_target_height = self._get_target_input_height()
        self._reset_playback_catchup()

        while stop_flag_check():
            try:
                seek_before_read: int | None = None
                if self._feeder_deferred_seek_read is not None:
                    seek_before_read = self._feeder_deferred_seek_read
                    self._feeder_deferred_seek_read = None

                # 0. Guard: feeder_parameters must be initialised before we can process.
                if self.feeder_parameters is None:
                    time.sleep(0.005)
                    continue

                # VP-19: refresh cached height before seeks so FPS-cap restarts use the new size.
                prev_cached_height = cached_target_height
                (
                    cached_resize_toggle,
                    cached_resize_size,
                    cached_target_height,
                    _,
                ) = VideoProcessor._refresh_feeder_input_resize_cache(
                    self.main_window.control,
                    cached_toggle=cached_resize_toggle,
                    cached_size=cached_resize_size,
                    cached_height=cached_target_height,
                )
                if cached_target_height != prev_cached_height:
                    # Same-frame benchmark caches RGB at the old size; drop it so
                    # the next decode picks up the new target height.
                    self._benchmark_same_frame_rgb_cache = None
                    if not is_segment_mode and not self.recording:
                        if self._preview_fps_cap_active or self._used_ffmpeg_cap:
                            self._restart_preview_fps_cap_stream(
                                self.current_frame_number, cached_target_height
                            )
                        elif self._input_downscale_needed(cached_target_height):
                            self._ffmpeg_scale_input_active = True
                            self._restart_ffmpeg_sequential_input(
                                self.current_frame_number, cached_target_height
                            )
                        elif self._ffmpeg_scale_input_active:
                            self._stop_recording_ffmpeg_input_stream()
                            self._ffmpeg_scale_input_active = False

                # 0b. Interactive timeline scrub during playback (no full pipeline teardown).
                pending_interactive_seek: int | None = None
                with self.state_lock:
                    if self._interactive_playback_seek_pending is not None:
                        pending_interactive_seek = (
                            self._interactive_playback_seek_pending
                        )
                        self._interactive_playback_seek_pending = None
                if pending_interactive_seek is not None:
                    pending_processing_seek = self._timeline_to_processing_frame(
                        pending_interactive_seek
                    )
                    if os.environ.get("VISIOMASTER_PERF_SEEK", "").strip().lower() in (
                        "1",
                        "true",
                        "yes",
                        "on",
                    ):
                        print(
                            "[VISIOMASTER_PERF_SEEK] feeder applied "
                            f"interactive_pending source_fn={pending_interactive_seek} "
                            f"processing_fn={pending_processing_seek}"
                        )
                    with self.state_lock:
                        self._clear_frames_to_display_and_profiles()
                        self.current_frame_number = pending_processing_seek
                        self.next_frame_to_display = pending_processing_seek
                    self._clear_frame_and_raw_queues()
                    if self._using_ffmpeg_sequential_input():
                        if not self._restart_preview_fps_cap_stream(
                            pending_processing_seek, cached_target_height
                        ):
                            print(
                                "[ERROR] FFmpeg input stream could not seek; stopping feeder."
                            )
                            break
                        seek_before_read = None
                    else:
                        seek_before_read = pending_processing_seek
                    self.consecutive_read_errors = 0
                    self._audio_sync_last_seek_monotonic = time.perf_counter()
                    self._clear_sequential_detection_feed_state()
                    if self._playback_benchmark_same_frame_active:
                        self._benchmark_same_frame_rgb_cache = None
                        self._benchmark_same_frame_seq = int(pending_processing_seek)
                        self._benchmark_same_frame_anchor_fn = int(
                            pending_interactive_seek
                        )

                # 1. Mode-specific stop logic
                if is_segment_mode:
                    if self.current_segment_end_frame is None:
                        time.sleep(0.01)  # Wait for the segment to be configured
                        continue
                    if self.current_frame_number > self.current_segment_end_frame:
                        # This segment is finished, the feeder's job is done.
                        print(
                            f"[INFO] Feeder: Reached end of segment {self.current_segment_index + 1}. Stopping feed."
                        )
                        break
                else:  # Standard mode
                    if (
                        self.is_playing_segments
                        and not self.recording
                        and self._playback_segment_end is not None
                        and self.current_frame_number > self._playback_segment_end
                    ):
                        if not self._playback_segment_shown():
                            time.sleep(0.002)
                            continue
                        next_start = self._advance_playback_segment()
                        if next_start is None:
                            break
                        if self.main_window.liveSoundButton.isChecked():
                            self._segment_sound_show_at = 0.0
                            self._segment_sound_frame = int(next_start)
                        print(
                            f"[INFO] Feeder: playback segment "
                            f"{self._playback_segment_index + 1}/"
                            f"{len(self._playback_segments)} "
                            f"starts at frame {next_start}."
                        )
                        seek_result = self._seek_feeder_read_to(
                            next_start, cached_target_height
                        )
                        if seek_result == "stop":
                            print(
                                "[ERROR] FFmpeg input stream could not jump to the "
                                "next playback segment; stopping feeder."
                            )
                            break
                        seek_before_read = seek_result
                    if self.current_frame_number > self.max_frame_number:
                        break  # End of video
                    if (
                        self._playback_unreadable_from is not None
                        and self.current_frame_number >= self._playback_unreadable_from
                    ):
                        self._end_unreadable_input()
                        break

                # 2. Buffer control
                # VP-22: Enforce hard cap on frames_to_display to bound memory usage.
                if len(self.frames_to_display) >= self.max_frames_to_display_size:
                    time.sleep(0.005)  # Wait 5ms (display dict full)
                    continue
                _raw_q = self._raw_frame_queue
                _raw_sz = _raw_q.qsize() if _raw_q is not None else 0
                in_flight_frames = (
                    len(self.frames_to_display)
                    + self._total_frame_queue_size()
                    + _raw_sz
                )
                if in_flight_frames >= self.max_display_buffer_size:
                    time.sleep(0.005)  # Wait 5ms (buffer full)
                    continue
                if (
                    self._total_frame_queue_size() + _raw_sz
                    >= self._preview_queue_limit()
                ):
                    time.sleep(0.002)
                    continue

                # 2a. Preview slower than the clip: skip source frames instead of
                # playing in slow motion.
                if seek_before_read is None:
                    self._skip_input_to_playback_clock()

                # 2b. Audio-master preview: seek read position toward the ffplay timeline
                # when processing cannot keep up; otherwise preview stays in slow motion while
                # audio runs at real time.
                # AV1: OpenCV decode + frame seeks are very heavy; catch-up seeks cause storms
                # and freezes — keep read position sequential and accept A/V drift in preview.
                if (
                    seek_before_read is None
                    and not is_segment_mode
                    and not self.recording
                    and self._wall_clock_use_audio_file_rate
                    and self._segment_sound_frame is None
                    and self._playback_use_wall_clock
                    and not self.is_av1_codec
                    and not self._playback_benchmark_same_frame_active
                ):
                    now_seek = time.perf_counter()
                    min_lag, slices, max_step, min_interval = (
                        self._get_audio_sync_feeder_tuning()
                    )
                    if now_seek - self._audio_sync_last_seek_monotonic >= min_interval:
                        target_eff = self._advance_past_skipped_for_display(
                            self._expected_frame_from_wall_clock()
                        )
                        cur_fn = int(self.current_frame_number)
                        lag = int(target_eff) - cur_fn
                        if lag >= min_lag:
                            # Spread correction: move only a fraction of the lag per seek (capped).
                            raw_step = max(1, (lag + slices - 1) // slices)
                            step = min(raw_step, max_step)
                            jump_to = min(
                                cur_fn + step,
                                int(target_eff),
                                int(self.max_frame_number),
                            )
                            if jump_to > cur_fn:
                                self._audio_sync_last_seek_monotonic = now_seek
                                with self.state_lock:
                                    self.current_frame_number = jump_to
                                    # Do not bump next_frame_to_display here: the display loop
                                    # picks the best frame <= wall-clock target; forcing it ahead
                                    # of decoded frames made store_frame_to_display reject work and
                                    # starve the UI when catch-up retried without a read (issue: loop
                                    # of seek+clear+continue never reached read_frame/enqueue).
                                    self._clear_frames_to_display_and_profiles()
                                if self._using_ffmpeg_sequential_input():
                                    if not self._restart_preview_fps_cap_stream(
                                        jump_to, cached_target_height
                                    ):
                                        print(
                                            "[ERROR] FFmpeg input stream could not catch up; "
                                            "stopping feeder."
                                        )
                                        break
                                    seek_before_read = None
                                else:
                                    seek_before_read = jump_to
                                self._clear_frame_and_raw_queues()
                                self._clear_sequential_detection_feed_state()
                                print(
                                    f"[INFO] Feeder: audio-sync catch-up +{jump_to - cur_fn}f "
                                    f"({cur_fn}→{jump_to}, lag≈{lag}, target={target_eff}).",
                                    flush=True,
                                )
                                # Fall through: must read/enqueue at least one frame this iteration
                                # so workers can refill frames_to_display; otherwise lag stays high
                                # and we only seek+clear in a tight loop (frozen preview).

                if (
                    (is_segment_mode or self.recording)
                    and not self.ffmpeg_input_sp
                    and self.current_frame_number in self.main_window.dropped_frames
                ):
                    self._mark_skipped_frame(self.current_frame_number, "manual_drop")
                    self.current_frame_number += 1
                    self._feeder_deferred_seek_read = self.current_frame_number
                    continue

                # 3. Determine Input Resolution (Global Resize)
                target_height = cached_target_height

                _perf_stages_feed = (
                    _env_flag("VISIOMASTER_PERF_STAGES")
                    or bool(
                        self.main_window.control.get(
                            "PipelineProfileOverlayEnableToggle", False
                        )
                    )
                    or bool(
                        self.main_window.control.get(
                            "PipelineProfileDockEnableToggle", False
                        )
                    )
                )
                _bench_same = (
                    not is_segment_mode
                    and not self.recording
                    and self._playback_benchmark_same_frame_active
                )

                if _bench_same and self._benchmark_same_frame_rgb_cache is not None:
                    self.consecutive_read_errors = 0
                    frame_num_to_process = int(self.current_frame_number)
                    marker_timeline_frame, marker_data = (
                        self._marker_data_for_processing_frame(frame_num_to_process)
                    )
                    local_params_for_worker: FacesParametersTypes
                    local_control_for_worker: ControlTypes
                    with self.state_lock:
                        if marker_data and marker_data != last_marker_data:
                            print(
                                f"[INFO] Frame {marker_timeline_frame} is a marker. Updating feeder state."
                            )
                            self.feeder_parameters = copy.deepcopy(
                                marker_data["parameters"]
                            )
                            self.feeder_control = {}
                            for (
                                widget_name,
                                widget,
                            ) in self.main_window.parameter_widgets.items():
                                if widget_name in self.main_window.control:
                                    self.feeder_control[widget_name] = (
                                        widget.default_value
                                    )
                            if "control" in marker_data and isinstance(
                                marker_data["control"], dict
                            ):
                                self.feeder_control.update(
                                    cast(ControlTypes, marker_data["control"]).copy()
                                )
                            last_marker_data = marker_data
                        local_params_for_worker = self.feeder_parameters.copy()
                        local_control_for_worker = self.feeder_control.copy()
                        self._overlay_playback_live_control_keys(
                            local_control_for_worker
                        )
                    _t_feed_before_rgb = time.perf_counter()
                    frame_rgb = self._benchmark_same_frame_rgb_cache.copy()
                    _t_feed_after_rgb = time.perf_counter()
                    perf_pre = None
                    if _perf_stages_feed:
                        perf_pre = {
                            "read_frame_ms": 0.0,
                            "feeder_state_ms": 0.0,
                            "rgb_pack_ms": (_t_feed_after_rgb - _t_feed_before_rgb)
                            * 1000.0,
                        }
                    seq_fn = int(self._benchmark_same_frame_seq)
                    self._benchmark_same_frame_seq = seq_fn + 1
                    raw_task = (
                        seq_fn,
                        seq_fn,
                        frame_rgb,
                        local_params_for_worker,
                        local_control_for_worker,
                        perf_pre,
                        bool(_perf_stages_feed),
                        "video",
                    )
                    rq = self._raw_frame_queue
                    if rq is None:
                        raise RuntimeError("_raw_frame_queue is not initialized")
                    rq.put(raw_task)
                    continue

                _t_feed_read0 = time.perf_counter()
                if self.ffmpeg_input_sp:
                    ret, frame_bgr = self._read_frame_from_ffmpeg_input_stream()
                else:
                    ret, frame_bgr = misc_helpers.read_frame(
                        self.media_capture,
                        self.media_rotation,
                        preview_target_height=target_height,
                        seek_to_frame_first=seek_before_read,
                        upscaler=self._input_upscaler(),
                        keep_on_gpu=not _bench_same and self._keep_input_on_gpu(),
                    )
                _t_feed_after_read = time.perf_counter()
                if not ret:
                    if self.ffmpeg_input_sp:
                        remaining_frames = (
                            self.max_frame_number - self.current_frame_number
                        )
                        eof_like = (
                            self.current_frame_number
                            >= self.max_frame_number - TAIL_TOLERANCE
                            or remaining_frames <= self.max_consecutive_errors
                        )
                        if eof_like:
                            print("[INFO] Feeder: FFmpeg input stream EOF reached.")
                        else:
                            self.consecutive_read_errors += 1
                            self._mark_skipped_frame(
                                self.current_frame_number, "read_error"
                            )
                            self.stopped_by_error_limit = True
                            print(
                                "[WARN] Feeder: FFmpeg input stream terminated early "
                                f"at output frame {self.current_frame_number}/{self.max_frame_number}. "
                                "Treating this as corrupted input / read-error stop."
                            )
                        self._end_unreadable_input()
                        break

                    fn = self.current_frame_number

                    # 1) Segment mode: read failure near segment end -> treat as segment EOF/stop
                    if (
                        self.is_processing_segments
                        and self.current_segment_end_frame is not None
                    ):
                        if fn >= self.current_segment_end_frame - TAIL_TOLERANCE:
                            with self.state_lock:
                                # Advance past the segment end to trigger display_next_frame()'s segment-end branch
                                self.next_frame_to_display = (
                                    self.current_segment_end_frame + 1
                                )
                                # Optional: also advance the feeder's own frame counter to avoid other logic misinterpreting state
                                self.current_frame_number = (
                                    self.current_segment_end_frame + 1
                                )
                            print(
                                f"[INFO] Feeder: Treat read failure near segment tail as EOF (frame={fn})."
                            )
                            break

                    # 2) Standard mode: read failure near file end -> treat as EOF
                    if (
                        not is_segment_mode
                        and fn >= self.max_frame_number - TAIL_TOLERANCE
                    ):
                        if self._step_back_from_unreadable_frame():
                            continue
                        print(
                            f"[INFO] Feeder: Read failure near file end (frame={fn}/{self.max_frame_number}), treating as EOF."
                        )
                        self._end_unreadable_input()
                        break

                    # 3) Standard mode: unified read-failure skip logic (no longer
                    # depends on potentially inaccurate max_frame_number). Skip the
                    # unreadable frame and continue, but stop if too many
                    # consecutive failures suggest we actually reached EOF.
                    self.consecutive_read_errors += 1
                    self._mark_skipped_frame(self.current_frame_number, "read_error")

                    # Check if too many consecutive errors (likely reached actual EOF)
                    if self.consecutive_read_errors > self.max_consecutive_errors:
                        print(
                            f"[INFO] Feeder: Too many consecutive read errors ({self.consecutive_read_errors}), likely reached EOF. Stopping."
                        )
                        near_eof = fn >= self.max_frame_number - TAIL_TOLERANCE
                        if near_eof:
                            print(
                                "[INFO] Feeder: Consecutive read errors occurred near EOF; treating as EOF."
                            )
                        else:
                            self.stopped_by_error_limit = True
                        self._end_unreadable_input()
                        if is_segment_mode:
                            self.is_processing_segments = False
                        break

                    # Log skip and move to next frame
                    print(
                        f"[WARN] Feeder: Skipping unreadable frame {self.current_frame_number} "
                        f"(Total skipped: {self.total_skipped_frames}, Consecutive read errors: {self.consecutive_read_errors})."
                    )
                    self.current_frame_number += 1
                    self._feeder_deferred_seek_read = self.current_frame_number
                    continue  # Skip this frame and try the next one

                # Successfully read a frame, reset consecutive error counter
                self.consecutive_read_errors = 0

                frame_num_to_process = self.current_frame_number

                # Get marker data *only* for the exact frame
                marker_timeline_frame, marker_data = (
                    self._marker_data_for_processing_frame(frame_num_to_process)
                )

                local_params_for_worker: FacesParametersTypes
                local_control_for_worker: ControlTypes

                # Lock the state while reading/writing
                with self.state_lock:
                    if marker_data and marker_data != last_marker_data:
                        # This frame IS a marker, update the feeder's state
                        print(
                            f"[INFO] Frame {marker_timeline_frame} is a marker. Updating feeder state."
                        )

                        self.feeder_parameters = copy.deepcopy(
                            marker_data["parameters"]
                        )

                        # Reset controls to default first
                        self.feeder_control = {}
                        for (
                            widget_name,
                            widget,
                        ) in self.main_window.parameter_widgets.items():
                            if widget_name in self.main_window.control:
                                self.feeder_control[widget_name] = widget.default_value

                        if "control" in marker_data and isinstance(
                            marker_data["control"], dict
                        ):
                            self.feeder_control.update(
                                cast(ControlTypes, marker_data["control"]).copy()
                            )

                        last_marker_data = marker_data

                    # Use the (potentially updated) feeder state.
                    # Shallow copy only: same contract as _feed_webcam (parameters.copy /
                    # control.copy()). feeder_* are already snapshots (deepcopy on marker
                    # or at playback start); inner per-face dicts are treated read-only by
                    # workers. Deep-copying the full tree every frame cost ~several ms on
                    # busy projects and capped FPS vs pre-GPU-refactor builds.
                    local_params_for_worker = self.feeder_parameters.copy()
                    local_control_for_worker = self.feeder_control.copy()
                    self._overlay_playback_live_control_keys(local_control_for_worker)

                _t_feed_before_rgb = time.perf_counter()
                if isinstance(frame_bgr, GpuFrame):
                    frame_rgb = frame_bgr  # Already RGB.
                else:
                    frame_rgb = misc_helpers.bgr_uint8_to_rgb_contiguous(frame_bgr)
                _t_feed_after_rgb = time.perf_counter()

                perf_pre = None
                if _perf_stages_feed:
                    perf_pre = {
                        "read_frame_ms": (_t_feed_after_read - _t_feed_read0) * 1000.0,
                        "feeder_state_ms": (_t_feed_before_rgb - _t_feed_after_read)
                        * 1000.0,
                        "rgb_pack_ms": (_t_feed_after_rgb - _t_feed_before_rgb)
                        * 1000.0,
                    }
                if _bench_same:
                    if self._benchmark_same_frame_rgb_cache is None:
                        self._benchmark_same_frame_rgb_cache = frame_rgb.copy()
                    seq_fn = int(self._benchmark_same_frame_seq)
                    self._benchmark_same_frame_seq = seq_fn + 1
                    pipeline_rgb = self._benchmark_same_frame_rgb_cache.copy()
                    task_logical = seq_fn
                    task_display = seq_fn
                else:
                    pipeline_rgb = frame_rgb
                    task_logical = frame_num_to_process
                    task_display = frame_num_to_process
                    self._note_preview_frame_fed(frame_num_to_process)
                raw_task = (
                    task_logical,
                    task_display,
                    pipeline_rgb,
                    local_params_for_worker,
                    local_control_for_worker,
                    perf_pre,
                    bool(_perf_stages_feed),
                    "video",
                )
                rq = self._raw_frame_queue
                if rq is None:
                    raise RuntimeError("_raw_frame_queue is not initialized")
                rq.put(raw_task)

                # DO NOT START A WORKER HERE
                if not _bench_same:
                    self.current_frame_number += 1

            except Exception as e:
                print(
                    f"[ERROR] Error in _feed_video_loop (Mode: {'Segment' if is_segment_mode else 'Standard'}): {e}"
                )
                if is_segment_mode:
                    self.is_processing_segments = False
                else:
                    self.processing = False  # Stop the loop
                self._signal_detection_pipeline_end()
                if not (
                    self._detection_pipeline_thread
                    and self._detection_pipeline_thread.is_alive()
                ):
                    per_worker = max(1, len(self.worker_threads))
                    for _ in range(per_worker):
                        try:
                            self.frame_queue.put(None, block=False)
                        except queue.Full:
                            pass

        # Log summary of skipped frames at end
        if self.total_skipped_frames > 0:
            print(
                f"[INFO] Feeder loop finished. Total frames skipped: {self.total_skipped_frames}"
            )
            print(
                f"[INFO] Skip reasons: manual dropped frames={self.manual_dropped_skip_count}, read errors={self.read_error_skip_count}"
            )
            print(
                f"[INFO] Skipped frame numbers: {sorted(list(self.skipped_frames)[:100])}{'...' if len(self.skipped_frames) > 100 else ''}"
            )

    def _drain_raw_frame_queue_for_live(self) -> int:
        """Drop tasks waiting in ``_raw_frame_queue`` (not yet consumed by detection).

        For webcam/screen, preview and virtual cam already prefer the *latest* processed
        frame; without draining, sequential detection would still run on stale captures
        and waste GPU. Returns how many tasks were removed.
        """
        return self._drain_raw_frame_queue()

    def _feed_webcam(self):
        """Feeder logic for webcam streaming."""
        while self.processing:
            try:
                _wrq = self._raw_frame_queue
                _wrz = _wrq.qsize() if _wrq is not None else 0
                in_flight_frames = (
                    len(self.webcam_frames_to_display.queue)
                    + self._total_frame_queue_size()
                    + _wrz
                )
                if in_flight_frames >= self.max_display_buffer_size:
                    time.sleep(0.005)  # Wait 5ms (buffer full)
                    continue

                _perf_stages_wcam = (
                    _env_flag("VISIOMASTER_PERF_STAGES")
                    or bool(
                        self.main_window.control.get(
                            "PipelineProfileOverlayEnableToggle", False
                        )
                    )
                    or bool(
                        self.main_window.control.get(
                            "PipelineProfileDockEnableToggle", False
                        )
                    )
                )
                _t_w_read0 = time.perf_counter()
                ret, frame_bgr = misc_helpers.read_frame(
                    self.media_capture, 0, preview_target_height=None
                )
                _t_w_after_read = time.perf_counter()
                if not ret:
                    print("[WARN] Feeder: Failed to read live capture frame.")
                    continue  # Try again

                _t_w_before_rgb = time.perf_counter()
                frame_rgb = misc_helpers.bgr_uint8_to_rgb_contiguous(frame_bgr)
                _t_w_after_rgb = time.perf_counter()

                # The worker pool expects a task.
                # For live capture (webcam/screen), read the *current* global parameters
                _t_w_before_params = time.perf_counter()
                with self.main_window.models_processor.model_lock:
                    local_params_for_worker = self.main_window.parameters.copy()
                    local_control_for_worker = self.main_window.control.copy()
                _t_w_after_params = time.perf_counter()

                logical_live = int(self.current_frame_number)
                perf_pre_w = None
                if _perf_stages_wcam:
                    perf_pre_w = {
                        "read_frame_ms": (_t_w_after_read - _t_w_read0) * 1000.0,
                        "rgb_pack_ms": (_t_w_after_rgb - _t_w_before_rgb) * 1000.0,
                        "feeder_params_lock_ms": (
                            _t_w_after_params - _t_w_before_params
                        )
                        * 1000.0,
                    }
                raw_live = (
                    logical_live,
                    0,
                    frame_rgb,
                    local_params_for_worker,
                    local_control_for_worker,
                    perf_pre_w,
                    bool(_perf_stages_wcam),
                    "live",
                )
                wrq = self._raw_frame_queue
                if wrq is None:
                    raise RuntimeError("_raw_frame_queue is not initialized")
                _dropped_raw = self._drain_raw_frame_queue_for_live()
                if _dropped_raw and _env_flag("VISIOMASTER_LIVE_DROP_LOG"):
                    print(
                        f"[INFO] Live feeder: dropped {_dropped_raw} stale raw frame(s) "
                        "so detection tracks the newest capture.",
                        flush=True,
                    )
                wrq.put(raw_live)
                self.current_frame_number += 1

            except Exception as e:
                print(f"[ERROR] Error in _feed_webcam loop: {e}")
                self.processing = False
                self._signal_detection_pipeline_end()
                if not (
                    self._detection_pipeline_thread
                    and self._detection_pipeline_thread.is_alive()
                ):
                    per_worker = max(1, len(self.worker_threads))
                    for _ in range(per_worker):
                        try:
                            self.frame_queue.put(None, block=False)
                        except queue.Full:
                            pass

    def _mark_skipped_frame(self, frame_number: int, reason: str) -> None:
        """Track skipped-frame reasons for later audio-rebuild diagnostics."""
        self.skipped_frames.add(frame_number)
        self.total_skipped_frames += 1
        if self.recording and self._recording_journal is not None:
            try:
                self._recording_journal.skip(frame_number)
            except OSError as e:
                print(f"[WARN] Could not note skipped frame {frame_number}: {e}")

        if reason == "manual_drop":
            self.manual_dropped_skip_count += 1
        elif reason == "read_error":
            self.read_error_skip_count += 1

    def _get_audio_sync_feeder_tuning(self) -> tuple[int, int, int, float]:
        """Catch-up tuning from settings (Video Playback → audio sync child controls)."""
        c = self.main_window.control
        try:
            min_lag = int(c.get("VideoPlaybackAudioSyncMinLagSlider", 8))
        except (TypeError, ValueError):
            min_lag = 8
        try:
            slices = int(c.get("VideoPlaybackAudioSyncCatchupSlicesSlider", 5))
        except (TypeError, ValueError):
            slices = 5
        try:
            max_step = int(c.get("VideoPlaybackAudioSyncMaxStepSlider", 12))
        except (TypeError, ValueError):
            max_step = 12
        try:
            interval = float(
                c.get("VideoPlaybackAudioSyncMinSeekIntervalDecimalSlider", 0.04)
            )
        except (TypeError, ValueError):
            interval = 0.04

        min_lag = max(2, min(60, min_lag))
        slices = max(2, min(15, slices))
        max_step = max(1, min(90, max_step))
        interval = max(0.01, min(0.30, interval))
        return min_lag, slices, max_step, interval

    def resolve_live_preview_start(
        self, requested_frame: int, source_fps: float
    ) -> tuple[int, float]:
        """Return the preceding video keyframe used as the preview origin."""
        requested_frame = max(0, int(requested_frame))
        if not self.media_path or source_fps <= 0:
            return requested_frame, requested_frame / max(source_fps, 1.0)

        requested_time = requested_frame / float(source_fps)
        args = [
            "ffprobe",
            "-v",
            "error",
            "-read_intervals",
            f"{requested_time:.6f}%+0.25",
            "-select_streams",
            "v:0",
            "-skip_frame",
            "nokey",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "csv=p=0",
            self.media_path,
        ]
        try:
            result = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if result.returncode != 0:
                raise RuntimeError(result.stderr.strip() or "ffprobe failed")

            keyframe_times: list[float] = []
            for line in result.stdout.splitlines():
                try:
                    timestamp = float(line.split(",", 1)[0].strip())
                except ValueError:
                    continue
                if 0 <= timestamp <= requested_time + (1.0 / source_fps):
                    keyframe_times.append(timestamp)
            if not keyframe_times:
                raise RuntimeError("no preceding video keyframe returned")

            keyframe_time = max(keyframe_times)
            keyframe_frame = min(
                requested_frame,
                max(0, int(round(keyframe_time * source_fps))),
            )
            print(
                "[INFO] Live preview keyframe alignment: "
                f"requested frame {requested_frame} ({requested_time:.3f}s) -> "
                f"frame {keyframe_frame} ({keyframe_time:.3f}s)."
            )
            return keyframe_frame, keyframe_time
        except Exception as e:
            print(
                "[WARN] Could not resolve a live-preview keyframe; "
                f"using requested frame {requested_frame}: {e}"
            )
            return requested_frame, requested_time

    def _valid_playback_marker_pairs(self) -> list[tuple[int, int]]:
        raw = getattr(self.main_window, "job_marker_pairs", None) or []
        pairs: list[tuple[int, int]] = []
        for pair in raw:
            if not pair or len(pair) < 2 or pair[1] is None:
                continue
            start_f, end_f = int(pair[0]), int(pair[1])
            if start_f < end_f:
                pairs.append((start_f, end_f))
        pairs.sort()
        return pairs

    def _snap_playback_segment_start(self, frame: int) -> int | None:
        """Fit ``frame`` into a marker pair. Returns None when there is nothing to play."""
        pairs = self._valid_playback_marker_pairs()
        if not pairs:
            self.is_playing_segments = False
            self._playback_segments = []
            self._playback_segment_end = None
            return None
        self._playback_segments = pairs
        self.is_playing_segments = True
        frame = int(frame)
        for index, (start_f, end_f) in enumerate(pairs):
            if frame < start_f or start_f <= frame < end_f:
                if frame < start_f:
                    frame = start_f
                self._playback_segment_index = index
                self._playback_segment_end = end_f
                return frame
        self._playback_segment_index = 0
        self._playback_segment_end = pairs[0][1]
        return pairs[0][0]

    def _advance_playback_segment(self) -> int | None:
        pairs = self._playback_segments
        if not pairs:
            return None
        self._playback_segment_index = (self._playback_segment_index + 1) % len(pairs)
        start_f, end_f = pairs[self._playback_segment_index]
        self._playback_segment_end = end_f
        return start_f

    def _playback_segment_shown(self) -> bool:
        """True once every frame read from the current segment has been displayed.

        The jump to the next segment empties the buffers, so going earlier would cut
        the end of this one.
        """
        last_fed = self._playback_last_fed
        if last_fed is None or self.next_frame_to_display > last_fed:
            self._playback_segment_idle_since = 0.0
            return True
        raw_queue = self._raw_frame_queue
        if (
            self.frames_to_display
            or self._safe_unfinished_tasks() > 0
            or (raw_queue is not None and raw_queue.qsize() > 0)
        ):
            self._playback_segment_idle_since = 0.0
            return False
        # Nothing left on its way: the last frame was lost, do not wait forever.
        now = time.perf_counter()
        if self._playback_segment_idle_since <= 0.0:
            self._playback_segment_idle_since = now
        return now - self._playback_segment_idle_since > 0.5

    def _hold_picture_for_segment_sound(self) -> bool:
        """Restart the live sound at a new segment. True while the picture must wait.

        ffplay needs a moment to be heard, so it starts when the first frame is ready
        and the frame is shown after the same delay as when playback starts.
        """
        start_frame = self._segment_sound_frame
        if start_frame is None:
            return False
        if self._segment_sound_show_at <= 0.0:
            if self.ffplay_sound_sp:
                self.stop_live_sound()  # Still playing what follows the last segment.
            if not self.frames_to_display:
                return True
            self.start_live_sound(at_frame=start_frame)
            self._segment_sound_show_at = (
                time.perf_counter() + self._audio_start_delay_ms() / 1000.0
            )
            return True
        if time.perf_counter() < self._segment_sound_show_at:
            return True
        if self._wall_clock_use_audio_file_rate:
            self._playback_clock_t0 = self._audio_sync_wall_t0
            self._playback_clock_anchor_frame = start_frame
        self._segment_sound_frame = None
        return False

    def _seek_feeder_read_to(
        self, processing_frame: int, target_height: int
    ) -> int | None | str:
        """Move the feeder read cursor.

        Returns the OpenCV seek frame, None when FFmpeg already restarted, or
        the string "stop" when that restart failed.
        """
        with self.state_lock:
            self.current_frame_number = int(processing_frame)
            self.next_frame_to_display = int(processing_frame)
            self._clear_frames_to_display_and_profiles()
        self._clear_frame_and_raw_queues()
        self._clear_sequential_detection_feed_state()
        self._reset_playback_catchup()
        if self._playback_use_wall_clock and not self._wall_clock_use_audio_file_rate:
            # The clock counts from the new position, when its first frame shows.
            self._playback_clock_t0 = time.perf_counter()
            self._playback_clock_anchor_frame = int(processing_frame)
            self._playback_clock_wait_first_frame = True
        if self._using_ffmpeg_sequential_input():
            if not self._restart_preview_fps_cap_stream(
                int(processing_frame), target_height
            ):
                return "stop"
            return None
        return int(processing_frame)

    def _timeline_frame_from_ui(self) -> int:
        """Playback timeline index from the seek slider (clamped). Used to keep audio/ffplay aligned after seek/stop/play."""
        if self.file_type != "video":
            return int(self.next_frame_to_display)
        try:
            fn = int(self.main_window.videoSeekSlider.value())
        except (TypeError, ValueError):
            fn = int(self.next_frame_to_display)
        try:
            # The slider counts source frames; with an FPS cap max_frame_number counts
            # capped output frames, and clamping to it would start the clock too early
            # and freeze the preview until it caught up.
            max_fn = int(
                self.main_window.videoSeekSlider.maximum()
                if self._used_ffmpeg_cap
                else self.max_frame_number
            )
        except (TypeError, ValueError):
            max_fn = fn
        if max_fn < 0:
            max_fn = fn
        return max(0, min(fn, max_fn))

    def _frame_fed_before(self, frame_number: int) -> int:
        """The frame that went through the pipeline before this one."""
        return self._playback_gap_prev.get(frame_number, frame_number - 1)

    def frame_reaches_multiple(self, frame_number: int, interval: int) -> bool:
        """True once every ``interval`` source frames, also when some are skipped."""
        if interval <= 1:
            return True
        before = self._frame_fed_before(frame_number)
        return frame_number // interval != before // interval

    def _reset_playback_catchup(self) -> None:
        self._playback_gap_prev.clear()
        self._playback_gap_next.clear()
        self._playback_feed_times.clear()
        self._playback_last_fed = None
        self._playback_input_end = None
        self._playback_unreadable_from = None
        self._playback_latency_sec = 0.0
        self._playback_catchup_until = 0.0
        self._playback_stride = 1.0
        self._playback_ideal_frame = 0.0
        self._playback_last_read_t = 0.0
        self._playback_shown_gap = 1

    def _end_unreadable_input(self) -> None:
        """The reader cannot go on: finish with the frames it already sent."""
        with self.state_lock:
            if (
                self._is_plain_preview_playback()
                and self._playback_last_fed is not None
            ):
                # Those frames are still being processed or waiting to be shown.
                self._playback_input_end = self._playback_last_fed
            else:
                # A recording drains its pending frames by itself after this.
                self.next_frame_to_display = self.max_frame_number + 1

    def _step_back_from_unreadable_frame(self) -> bool:
        """Read the previous frame instead, if the preview had skipped it.

        Catching up with the clock can jump straight to the last frame. When that
        one cannot be read, the preview would end where the jump started.
        """
        frame = int(self.current_frame_number)
        last = self._playback_last_fed
        if not self._is_plain_preview_playback() or last is None or frame - 1 <= last:
            return False
        self._playback_unreadable_from = frame
        self.current_frame_number = frame - 1
        self._feeder_deferred_seek_read = frame - 1
        return True

    def _is_plain_preview_playback(self) -> bool:
        return (
            self.file_type == "video"
            and not self.recording
            and not self.is_processing_segments
            and not self._playback_benchmark_same_frame_active
        )

    def _preview_queue_limit(self) -> int:
        """Frames allowed to wait for a worker.

        A long queue adds seconds of delay when processing is slower than the clip,
        and those frames would be shown late or not at all.
        """
        if not self._is_plain_preview_playback() or (
            not self.playback_started
            and self.main_window.control.get("VideoPlaybackBufferingToggle", False)
        ):
            return self.max_display_buffer_size
        if time.perf_counter() < self._playback_catchup_until:
            return 3  # Enough to keep the workers busy.
        return max(self.num_threads, len(self.worker_threads)) + 2

    def _note_preview_frame_fed(self, frame_number: int) -> None:
        last = self._playback_last_fed
        self._playback_last_fed = frame_number
        if not self._is_plain_preview_playback():
            return
        if last is not None and frame_number > last + 1:
            self._playback_gap_prev[frame_number] = last
            self._playback_gap_next[last] = frame_number
        else:
            self._playback_gap_prev.pop(frame_number, None)
            if last is not None:
                self._playback_gap_next.pop(last, None)
        self._playback_feed_times[frame_number] = time.perf_counter()
        for table in (
            self._playback_gap_prev,
            self._playback_gap_next,
            self._playback_feed_times,
        ):
            while len(table) > 512:
                table.pop(next(iter(table)), None)

    def _note_preview_frame_ready(self, frame_number: int) -> None:
        """Measure how long a frame takes from the reader to the display buffer."""
        fed_at = self._playback_feed_times.pop(frame_number, None)
        if (
            fed_at is None
            or self._playback_clock_wait_first_frame
            or fed_at < self._playback_clock_t0
        ):
            return  # Includes the time spent loading models.
        latency = time.perf_counter() - fed_at
        ema = self._playback_latency_sec
        self._playback_latency_sec = (
            latency if ema <= 0.0 else 0.85 * ema + 0.15 * latency
        )

    @staticmethod
    def playback_catchup_frame(
        current: int,
        clock_frame: int,
        lead_frames: int,
        *,
        catching_up: bool,
        stride: float = 1.0,
        ideal_frame: float = 0.0,
        limits: Sequence[int] = (),
    ) -> int:
        """Next frame to read so that the preview follows the clock.

        Nothing is skipped until reading falls behind the clock. From then on the
        reader aims ``lead_frames`` ahead, so frames are ready when they are due.
        Reads come in bursts (workers finish together), so the frames are spread
        ``stride`` apart from ``ideal_frame`` instead of all being the newest one.
        ``limits`` are frames that must not be jumped over.
        """
        if current >= clock_frame and not catching_up:
            return current
        target = clock_frame + max(0, lead_frames)
        if catching_up:
            target = max(target, min(round(ideal_frame), target + round(6 * stride)))
        for limit in limits:
            if limit >= current:
                target = min(target, limit)
        return max(current, target)

    def _skip_input_to_playback_clock(self) -> None:
        """Discard source frames that processing has no time for (preview only)."""
        if (
            not self._is_plain_preview_playback()
            or not self._playback_use_wall_clock
            or self._playback_clock_t0 <= 0.0
            or self._playback_clock_wait_first_frame
            or (self.is_playing_segments and self._wall_clock_use_audio_file_rate)
        ):
            return
        now = time.perf_counter()
        current = int(self.current_frame_number)
        clock_frame = self._expected_frame_from_wall_clock()
        rate = float(self.fps) if self.fps > 0 else 30.0
        if (
            clock_frame - current > PREVIEW_MAX_SKIP_SEC * 2 * rate
            and not self.main_window.liveSoundButton.isChecked()
        ):
            # Even reading is slower than the clip: skipping more cannot help.
            self._playback_clock_t0 = now
            self._playback_clock_anchor_frame = current
            return
        limits = [
            int(self.max_frame_number),
            current + max(1, int(rate * PREVIEW_MAX_SKIP_SEC)),
        ]
        if self.is_playing_segments and self._playback_segment_end is not None:
            limits.append(int(self._playback_segment_end))
        if not self._used_ffmpeg_cap:
            # With an FPS cap, the marker lookup already covers skipped frames.
            limits.extend(int(m) for m in list(self.main_window.markers))
        lead_sec = min(2.0, self._playback_latency_sec * 1.25)
        elapsed = min(1.0, now - self._playback_last_read_t)
        self._playback_last_read_t = now
        self._playback_stride += 0.05 * (elapsed * rate - self._playback_stride)
        stride = max(1.0, self._playback_stride)
        self._playback_ideal_frame += stride
        target = self.playback_catchup_frame(
            current,
            clock_frame,
            int(math.ceil(lead_sec * rate)),
            catching_up=now < self._playback_catchup_until,
            stride=stride,
            ideal_frame=self._playback_ideal_frame,
            limits=limits,
        )
        if abs(self._playback_ideal_frame - target) > 1.0:
            self._playback_ideal_frame = float(target)
        if target <= current:
            return
        self._playback_catchup_until = now + 1.0
        while self.processing and self.current_frame_number < target:
            wanted = min(16, target - self.current_frame_number)
            done = self._discard_input_frames(wanted)
            self.current_frame_number += done
            if done < wanted:
                return  # The next read reports the end of the file or the error.

    def _discard_input_frames(self, count: int) -> int:
        proc = self.ffmpeg_input_sp
        if not proc:
            return misc_helpers.skip_frames(self.media_capture, count)
        done = 0
        if self.ffmpeg_input_prefetched_frame is not None:
            self.ffmpeg_input_prefetched_frame = None
            done = 1
        frame_size = self.ffmpeg_input_width * self.ffmpeg_input_height * 3
        while done < count:
            try:
                raw = proc.stdout.read(frame_size)
            except Exception:
                break
            if not raw or len(raw) != frame_size:
                break
            done += 1
        return done

    def _expected_frame_from_wall_clock(self) -> int:
        """Frame index the wall clock says we should have reached (playback preview only)."""
        if not self._playback_use_wall_clock or self._playback_clock_t0 <= 0.0:
            return self.next_frame_to_display

        elapsed = time.perf_counter() - self._playback_clock_t0

        if self._wall_clock_use_audio_file_rate:
            r = max(0.5, float(self._audio_sync_rate))
            f = float(self._audio_sync_fps_file)
            if f <= 0:
                f = float(self.fps) if self.fps > 0 else 30.0
            fn = self._playback_clock_anchor_frame + int(elapsed * r * f)
        else:
            if self.fps <= 0:
                return self.next_frame_to_display
            fn = self._playback_clock_anchor_frame + int(elapsed * float(self.fps))

        return max(0, min(fn, self.max_frame_number))

    def _timeline_to_processing_frame(self, frame_number: int) -> int:
        """Map a source-timeline frame to the active pipeline's frame space."""
        if self._used_ffmpeg_cap:
            return self.source_to_output_frame(frame_number)
        return max(0, int(frame_number))

    def _processing_to_timeline_frame(self, frame_number: int) -> int:
        """Map an active pipeline frame back to the source-timeline frame space."""
        if self._used_ffmpeg_cap:
            return self.output_to_source_frame(frame_number)
        return max(0, int(frame_number))

    def _marker_data_for_processing_frame(self, frame_number: int) -> tuple[int, Any]:
        """Resolve marker state for a frame, including markers skipped by FPS sampling."""
        timeline_frame = self._processing_to_timeline_frame(frame_number)
        marker_data = self.main_window.markers.get(timeline_frame)
        if marker_data is not None or not self._used_ffmpeg_cap:
            return timeline_frame, marker_data

        prior_frames = [
            int(marker_frame)
            for marker_frame in self.main_window.markers
            if int(marker_frame) <= timeline_frame
        ]
        if not prior_frames:
            return timeline_frame, None
        marker_frame = max(prior_frames)
        return marker_frame, self.main_window.markers.get(marker_frame)

    def _advance_past_skipped_for_display(self, fn: int) -> int:
        while fn in self.skipped_frames and fn <= self.max_frame_number:
            fn += 1
        return fn

    @staticmethod
    def choose_display_frame(
        next_frame: int,
        ready_frames: Mapping[int, Any],
        *,
        draining_tail: bool,
        unfinished_tasks: int,
        force_finalize: bool,
    ) -> int:
        """Frame index to write next while playback or a recording tail drains.

        The expected frame is written as usual. The smallest ready frame is
        taken only when the expected one will not come: no task left in the
        workers, or the tail stall watchdog has fired. Taking it earlier swaps
        the last frames of a recording when N+1 is ready and N is still in a
        worker.
        """
        expected = int(next_frame)
        if (
            draining_tail
            and ready_frames
            and expected not in ready_frames
            and (int(unfinished_tasks) == 0 or force_finalize)
        ):
            return int(min(ready_frames))
        return expected

    def _show_playback_frame(self, frame: numpy.ndarray, frame_number: int) -> None:
        """Paint a frame of a moving preview, reduced to what the screen can show."""
        pixmap = common_widget_actions.get_preview_pixmap_from_frame(
            self.main_window, frame
        )
        graphics_view_actions.update_graphics_view(
            self.main_window, pixmap, frame_number, source_frame=frame
        )

    @Slot()
    def _restore_full_preview(self) -> None:
        """Once stopped, show the last frame with all its pixels: zooming in is sharp."""
        item = graphics_view_actions.get_base_pixmap_item(self.main_window)
        if item is None or item.pixmap().devicePixelRatio() == 1.0:
            return
        source = graphics_view_actions.get_last_preview_frame_source(self.main_window)
        if isinstance(source, numpy.ndarray):
            item.setPixmap(
                common_widget_actions.get_pixmap_from_frame(self.main_window, source)
            )

    def _skip_export_preview_paint(self, frame_number: int) -> bool:
        """True when this recorded frame should not be painted in the preview.

        Painting every frame holds the GIL in the GUI thread and slows down detection
        and the workers, so exports refresh the preview at a fixed rate. The last
        frame is always painted.
        """
        if not (self.recording or self.is_processing_segments):
            return False
        last_frame = (
            self.current_segment_end_frame
            if self.is_processing_segments
            else self.max_frame_number
        )
        now = time.perf_counter()
        if (
            last_frame is None or frame_number < last_frame
        ) and now - self._last_export_preview_paint < EXPORT_PREVIEW_INTERVAL_SEC:
            return True
        self._last_export_preview_paint = now
        return False

    def display_next_frame(self):
        """
        The core metronome loop.
        This function is called repeatedly via QTimer.singleShot.
        """

        # 0. Check for end-of-media FIRST (before processing flag check)
        # This ensures we finalize even if feeder stopped due to errors
        is_playback_loop_enabled = self.main_window.control["VideoPlaybackLoopToggle"]
        should_stop_playback = False
        should_finalize_default_recording = False

        if self.file_type == "video":
            if self.is_processing_segments:
                # --- Segment Recording Stop Logic ---
                if (
                    self.current_segment_end_frame is not None
                    and self.next_frame_to_display > self.current_segment_end_frame
                ):
                    print(
                        f"[INFO] Segment {self.current_segment_index + 1} end frame ({self.current_segment_end_frame}) reached."
                    )
                    self.stop_current_segment()  # Segment logic handles its own stop
                    return
            elif (
                self.next_frame_to_display
                > (
                    self.max_frame_number
                    if self._playback_input_end is None
                    else self._playback_input_end
                )
                and not self._playback_benchmark_same_frame_active
            ):
                # --- Default Playback/Recording Stop Logic ---
                if self.recording:
                    pending_tasks = int(
                        max(0, getattr(self.frame_queue, "unfinished_tasks", 0))
                    )
                    if not self.frames_to_display and (
                        pending_tasks == 0 or self.tail_force_finalize_due_to_stall
                    ):
                        print("[INFO] End of media reached.")
                        should_finalize_default_recording = True
                elif is_playback_loop_enabled:
                    print("[INFO] End of media reached.")
                    self.next_frame_to_display = 1
                    self.main_window.videoSeekSlider.blockSignals(True)
                    self.main_window.videoSeekSlider.setValue(
                        self.next_frame_to_display
                    )
                    self.main_window.videoSeekSlider.blockSignals(False)
                    should_stop_playback = True
                else:
                    print("[INFO] End of media reached.")
                    should_stop_playback = True

            if should_finalize_default_recording:
                self._finalize_default_style_recording()
                return
            elif should_stop_playback:
                # Loop restarts immediately and needs a settled pipeline; a plain
                # end-of-media stop can clean up off the GUI thread.
                self.stop_processing(block=bool(is_playback_loop_enabled))
                if is_playback_loop_enabled:
                    # The stop leaves the slider where playback started, which is not
                    # the beginning when Play was pressed midway.
                    self.main_window.videoSeekSlider.blockSignals(True)
                    self.main_window.videoSeekSlider.setValue(0)
                    self.main_window.videoSeekSlider.blockSignals(False)
                    self.process_video()
                return

        # 1. Stop check (after end-of-media check)
        if not self.processing:  # General check (if stop_processing was called)
            return

        # --- Metronome scheduling (VP-PERF-01): arm the *next* tick only after we
        # successfully paint a frame (see end of this method). If we returned early
        # because the buffer is not ready, use a short retry without advancing the
        # cadence clock — otherwise we "lose" display slots and cap FPS below nominal.
        _retry_ms = max(2, min(12, int(self.target_delay_sec * 250)))

        # The encoder is behind: leave the frame in the buffer, which holds back the
        # feeder, instead of waiting for FFmpeg on the GUI thread.
        if self._recording_writer is not None and self._recording_writer.full:
            self._arm_display_metronome_retry_ms(_retry_ms)
            return

        # Decoupled smooth: between buffer frames, repaint only (metronome / S).
        if (
            self._preview_any_decouple_display_active()
            and self._smooth_decouple_substep > 0
        ):
            if self._preview_smooth_decouple_linear_active():
                if self._smooth_decouple_curr is None:
                    self._smooth_decouple_substep = 0
                else:
                    self._smooth_decouple_present_tick()
                    S = self._smooth_decouple_steps_per_frame_effective()
                    self._smooth_decouple_substep = (
                        self._smooth_decouple_substep + 1
                    ) % S
                    self.playback_frames_displayed += 1
                    self._arm_display_metronome_after_frame_shown()
                    return
            if self._neural_decouple_curr is None:
                self._smooth_decouple_substep = 0
            else:
                self._neural_decouple_present_tick()
                S = self._smooth_decouple_steps_per_frame_effective()
                self._smooth_decouple_substep = (self._smooth_decouple_substep + 1) % S
                self.playback_frames_displayed += 1
                self._arm_display_metronome_after_frame_shown()
                return

        if self._hold_picture_for_segment_sound():
            self._arm_display_metronome_retry_ms(_retry_ms)
            return

        # --- 6. Get the frame to display (if ready) ---
        frame = None
        frame_number_to_display = 0  # Used for UI update
        profile_for_overlay = None
        preview_fg = self._preview_frame_gen_wanted()
        if preview_fg and self._preview_any_decouple_display_active():
            preview_fg = False
        preview_from_pending = False
        preview_skip_ffmpeg = False
        preview_skip_increment = False
        gpu_blend_for_view: Tuple[numpy.ndarray, numpy.ndarray, float] | None = None

        if not preview_fg:
            self._preview_frame_gen_pending = None
            self._preview_frame_gen_substep = 0
            self._preview_frame_gen_prev = None
            self._preview_frame_gen_prev_fn = None

        if preview_fg and self._preview_frame_gen_pending is not None:
            pf, pfn, pprof = self._preview_frame_gen_pending
            ss = self._preview_frame_gen_substep
            k_int = self._get_preview_frame_gen_intermediate_count()
            prev_arr = self._preview_frame_gen_prev
            preview_from_pending = True
            if ss < k_int:
                w = float(ss + 1) / float(k_int + 1)
                if (
                    prev_arr is not None
                    and prev_arr.shape == pf.shape
                    and prev_arr.dtype == pf.dtype
                ):
                    if (
                        self.file_type == "video"
                        and not self._preview_frame_interpolation_is_neural()
                        and self._preview_use_opengl_linear_display()
                    ):
                        gpu_blend_for_view = (prev_arr, pf, float(w))
                        frame = numpy.ascontiguousarray(pf).copy()
                    else:
                        frame = self._preview_frame_gen_lerp(prev_arr, pf, w)
                else:
                    frame = pf
                frame_number_to_display = pfn
                profile_for_overlay = None
                self._preview_frame_gen_substep = ss + 1
                preview_skip_ffmpeg = True
                preview_skip_increment = True
            else:
                frame = pf
                frame_number_to_display = pfn
                profile_for_overlay = pprof
                self._preview_frame_gen_pending = None
                self._preview_frame_gen_substep = 0
                self._preview_frame_gen_prev = pf.copy()
                if self.file_type == "video":
                    self._preview_frame_gen_prev_fn = pfn
                preview_skip_ffmpeg = False
                preview_skip_increment = False

        if not preview_from_pending:
            if self.file_type in LIVE_STREAM_FILE_TYPES:
                # --- Live stream (webcam / screen) — queue of latest processed frames ---
                if self.webcam_frames_to_display.empty():
                    self._arm_display_metronome_retry_ms(_retry_ms)
                    return  # Frame not ready, skip display
                _w_item = self.webcam_frames_to_display.get()
                if isinstance(_w_item, tuple) and len(_w_item) >= 2:
                    frame, profile_for_overlay = _w_item[0], _w_item[1]
                else:
                    frame = _w_item  # type: ignore[assignment]
                frame_number_to_display = 0  # Not relevant for live streams

            else:
                # --- Video/Image Logic (Dictionary) ---
                draining_tail = self._is_draining_tail()
                if (
                    self.file_type == "video"
                    and self._playback_use_wall_clock
                    and not draining_tail
                ):
                    target = self._advance_past_skipped_for_display(
                        self._expected_frame_from_wall_clock()
                    )

                    low = self.next_frame_to_display
                    while low in self.skipped_frames and low <= self.max_frame_number:
                        low += 1
                    self.next_frame_to_display = low

                    if low > target:
                        self._arm_display_metronome_retry_ms(_retry_ms)
                        return

                    candidates = [
                        k
                        for k in self.frames_to_display
                        if low <= k <= target and k not in self.skipped_frames
                    ]
                    if not candidates:
                        self._arm_display_metronome_retry_ms(_retry_ms)
                        return

                    best = max(candidates)
                    if self._playback_clock_wait_first_frame:
                        best = min(candidates)
                        self._playback_clock_t0 = time.perf_counter()
                        self._playback_clock_anchor_frame = best
                        self._playback_clock_wait_first_frame = False
                    self._playback_shown_gap = max(
                        1, min(12, best - self._frame_fed_before(best))
                    )
                    if best > low:
                        for k in list(self.frames_to_display.keys()):
                            if low <= k < best:
                                arr = self.frames_to_display.pop(k, None)
                                if arr is not None:
                                    del arr
                                self.frames_pipeline_profile.pop(k, None)
                        self.next_frame_to_display = best
                        if self._preview_any_decouple_display_active():
                            self._smooth_decouple_substep = 0
                        if best - low >= 10 and best not in self._playback_gap_prev:
                            print(
                                f"[INFO] Display: Wall-clock catch-up, skipping to frame {best} "
                                f"(target≤{target}, had been at {low})"
                            )

                    frame_number_to_display = self.next_frame_to_display
                else:
                    frame_number_to_display = self.choose_display_frame(
                        self.next_frame_to_display,
                        self.frames_to_display,
                        draining_tail=draining_tail,
                        unfinished_tasks=self._safe_unfinished_tasks(),
                        force_finalize=self.tail_force_finalize_due_to_stall,
                    )

                    # Skip frames that were corrupted/skipped during processing.
                    # Runs for normal playback and for the recording tail, so a
                    # flushed frame is not written if it was already dropped.
                    original_frame = frame_number_to_display
                    while (
                        frame_number_to_display in self.skipped_frames
                        and frame_number_to_display <= self.max_frame_number
                    ):
                        frame_number_to_display += 1

                    # Update next_frame_to_display to skip all consecutive skipped frames
                    if frame_number_to_display > original_frame:
                        skipped_count = frame_number_to_display - original_frame
                        print(
                            f"[INFO] Display: Advancing past {skipped_count} skipped frame(s), jumping to frame {frame_number_to_display}"
                        )
                        self.next_frame_to_display = frame_number_to_display
                        if self._preview_any_decouple_display_active():
                            self._smooth_decouple_substep = 0

                if frame_number_to_display not in self.frames_to_display:
                    if draining_tail:
                        if self._handle_tail_drain_wait(frame_number_to_display):
                            self._arm_display_metronome_retry_ms(_retry_ms)
                            return
                    else:
                        self._arm_display_metronome_retry_ms(_retry_ms)
                        return
                frame = self.frames_to_display.pop(frame_number_to_display)
                self.tail_pending_stall_start_sec = 0.0
                profile_for_overlay = self.frames_pipeline_profile.pop(
                    frame_number_to_display, None
                )

            frame = self._apply_frame_enhancer_temporal_smooth(
                frame,
                frame_number_to_display,
                is_live_stream=self.file_type in LIVE_STREAM_FILE_TYPES,
            )
            frame = self._apply_face_antiflicker(frame, frame_number_to_display)

            if preview_fg:
                k_int = self._get_preview_frame_gen_intermediate_count()
                if self.file_type == "video":
                    pfn = self._preview_frame_gen_prev_fn
                    if pfn is not None and pfn != self._frame_fed_before(
                        frame_number_to_display
                    ):
                        self._preview_frame_gen_prev = None
                prev_arr = self._preview_frame_gen_prev
                if (
                    prev_arr is not None
                    and prev_arr.shape == frame.shape
                    and prev_arr.dtype == frame.dtype
                ):
                    self._preview_frame_gen_pending = (
                        frame.copy(),
                        frame_number_to_display,
                        profile_for_overlay,
                    )
                    self._preview_frame_gen_substep = 0
                    w0 = 1.0 / float(k_int + 1)
                    if self._preview_frame_interpolation_is_neural():
                        frame = self._interpolate_live_pair(prev_arr, frame, float(w0))
                    else:
                        if self._preview_use_opengl_linear_display():
                            gpu_blend_for_view = (prev_arr, frame, float(w0))
                            frame = numpy.ascontiguousarray(frame).copy()
                        else:
                            frame = self._preview_frame_gen_lerp(prev_arr, frame, w0)
                    self._preview_frame_gen_substep = 1
                    profile_for_overlay = None
                    preview_skip_ffmpeg = True
                    preview_skip_increment = True
                else:
                    self._preview_frame_gen_prev = frame.copy()
                    if self.file_type == "video":
                        self._preview_frame_gen_prev_fn = frame_number_to_display

        # --- 7. Frame is ready: Process and Display ---
        self.current_frame = frame  # Update current frame state

        _ui_timeline_fn = frame_number_to_display
        if self._playback_benchmark_same_frame_active:
            _ui_timeline_fn = int(self._benchmark_same_frame_anchor_fn)
        elif self._used_ffmpeg_cap and self.fps > 0 and self.recording_source_fps > 0:
            src_slider_max = self.main_window.videoSeekSlider.maximum()
            _ui_timeline_fn = min(
                self.output_to_source_frame(frame_number_to_display),
                src_slider_max,
            )

        # Emit a signal every 500 frames to notify JobProcessor we are still alive
        if self.file_type not in LIVE_STREAM_FILE_TYPES and not preview_skip_increment:
            self.heartbeat_frame_counter += 1
            if self.heartbeat_frame_counter >= 500:
                self.heartbeat_frame_counter = 0
                self._maybe_log_pipeline_metrics()
                self.processing_heartbeat_signal.emit()

        # Send to Virtual Cam
        self.send_frame_to_virtualcam(frame)

        # Write to FFmpeg (skip preview-only blend ticks)
        if (self.is_processing_segments or self.recording) and not preview_skip_ffmpeg:
            if self._recording_writer is not None:
                # Snapshot: a marker may change the controls before it is written.
                self._recording_writer.submit(
                    frame_number_to_display,
                    partial(
                        VideoProcessor.resize_numpy_bgr_for_recording_stdin,
                        dict(self.main_window.control),
                        frame,
                    ),
                )
            else:
                log_prefix = (
                    f"segment {self.current_segment_index + 1}"
                    if self.is_processing_segments
                    else "recording"
                )
                print(
                    f"[WARN] FFmpeg stdin not available for {log_prefix} when trying to write frame {frame_number_to_display}."
                )

        # Update UI
        if self.file_type not in LIVE_STREAM_FILE_TYPES and not preview_skip_increment:
            # This is the metronome tick.
            if _ui_timeline_fn in self.main_window.markers:
                # Acquire lock to safely modify parameters and controls
                with self.main_window.models_processor.model_lock:
                    # 1. Load data from marker into main_window.parameters/control
                    video_control_actions.update_parameters_and_control_from_marker(
                        self.main_window, _ui_timeline_fn
                    )

                    # 2. Update all UI widgets to reflect the new state
                    video_control_actions.update_widget_values_from_markers(
                        self.main_window, _ui_timeline_fn
                    )

        # CREATE QPIXMAP JUST-IN-TIME (GUI Thread)
        _perf_disp = os.environ.get("VISIOMASTER_PERF_DISPLAY", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        _t_disp0 = time.perf_counter() if _perf_disp else 0.0
        if self._preview_smooth_decouple_linear_active():
            self._smooth_decouple_on_metronome_frame(
                frame, frame_number_to_display, profile_for_overlay
            )
            self._smooth_decouple_present_tick()
            S = self._smooth_decouple_steps_per_frame_effective()
            self._smooth_decouple_substep = (self._smooth_decouple_substep + 1) % S
        elif self._preview_neural_decouple_display_active():
            self._neural_decouple_on_metronome_frame(
                frame, frame_number_to_display, profile_for_overlay
            )
            self._neural_decouple_present_tick()
            S = self._smooth_decouple_steps_per_frame_effective()
            self._smooth_decouple_substep = (self._smooth_decouple_substep + 1) % S
        elif gpu_blend_for_view is not None and self.file_type == "video":
            pixmap = QPixmap()
            graphics_view_actions.update_graphics_view(
                self.main_window,
                pixmap,
                _ui_timeline_fn,
                gpu_blend=gpu_blend_for_view,
            )
        elif self._skip_export_preview_paint(frame_number_to_display):
            # Not painted, but the on-screen FPS must still count it.
            graphics_view_actions.record_preview_frame_tick(self.main_window)
        else:
            use_gl_upscale = (
                self.file_type == "video"
                and graphics_view_actions.preview_gl_spatial_upscale_preview_enabled(
                    self.main_window
                )
                and graphics_view_actions.ensure_video_preview_opengl_viewport(
                    self.main_window
                )
            )
            if use_gl_upscale:
                pixmap = QPixmap()
                graphics_view_actions.update_graphics_view(
                    self.main_window,
                    pixmap,
                    _ui_timeline_fn,
                    preview_frame_bgr=frame,
                )
            else:
                self._show_playback_frame(frame, _ui_timeline_fn)
        graphics_view_actions.update_pipeline_profile_overlay(
            self.main_window, profile_for_overlay
        )
        if _perf_disp:
            print(
                f"[PERF-DISPLAY] frame={frame_number_to_display} ui_timeline={_ui_timeline_fn} "
                f"ui_ms={(time.perf_counter() - _t_disp0) * 1000.0:.2f}",
                flush=True,
            )

        self.playback_frames_displayed += 1

        # --- 8. Clean up and Increment ---
        if self.file_type not in LIVE_STREAM_FILE_TYPES and not preview_skip_increment:
            # Increment for next frame
            self.next_frame_to_display += 1

        # Audio-master preview: if still behind the ffplay timeline, repaint soon so we
        # can consume newer frames from the buffer without waiting a full metronome step.
        if (
            self._wall_clock_use_audio_file_rate
            and self.file_type == "video"
            and self._playback_use_wall_clock
            and not self.recording
            and not self.is_av1_codec
            and not self._playback_benchmark_same_frame_active
        ):
            tgt_follow = self._advance_past_skipped_for_display(
                self._expected_frame_from_wall_clock()
            )
            if tgt_follow - self.next_frame_to_display >= 2:
                self._arm_display_metronome_retry_ms(max(1, min(6, _retry_ms // 2)))
                return

        # Advance cadence and schedule the next display tick only after painting.
        self._arm_display_metronome_after_frame_shown()

    def send_frame_to_virtualcam(self, frame: numpy.ndarray):
        """
        OPTIMIZED: Sends the given frame to the pyvirtualcam device.
        Removed sleep_until_next_frame() to prevent blocking the Main GUI Thread.
        The UI metronome (QTimer) already handles perfect timing and synchronization.
        """
        if self.main_window.control.get("SendVirtCamFramesEnableToggle", False):
            if not self.virtcam and not getattr(self, "_virtcam_error_latch", False):
                self.enable_virtualcam()

            if self.virtcam:
                height, width, _ = frame.shape
                if self.virtcam.height != height or self.virtcam.width != width:
                    print(
                        f"[INFO] VirtCam resolution changed "
                        f"({self.virtcam.width}x{self.virtcam.height} → {width}x{height}). "
                        f"Restarting virtual camera…"
                    )
                    self.enable_virtualcam()
                    return

                if self.virtcam:
                    try:
                        self.virtcam.send(frame)
                    except Exception as e:
                        print(
                            f"[WARN] Catastrophic failure sending frame to virtualcam: {e}"
                        )
                        self.disable_virtualcam()
                        # After disabling, which clears the latch: otherwise the
                        # camera is reopened (and fails again) on every frame.
                        self._virtcam_error_latch = True

    def set_number_of_threads(self, value):
        """Updates the thread count for the *next* worker pool."""
        if not value:
            value = 1
        # Stop processing if it's running, to apply the new count on next start
        if self.processing or self.is_processing_segments:
            print(
                f"[INFO] Setting thread count to {value}. Stopping active processing."
            )
            self.stop_processing()
        else:
            print(f"[INFO] Max Threads set as {value}. Will be applied on next run.")

        self.main_window.models_processor.set_number_of_threads(value)
        self.num_threads = value

    def _rebuild_frame_queue_from_control(self) -> None:
        """Resize frame_queue from Settings → General (applied when worker pool starts)."""
        try:
            mult = int(
                self.main_window.control.get(
                    "PipelineInflightBufferMultiplierSlider", 4
                )
            )
        except (TypeError, ValueError):
            mult = 4
        mult = max(2, min(24, mult))
        self.preroll_target = max(20, self.num_threads * 2)
        self.max_display_buffer_size = max(16, self.preroll_target * mult)
        self.frame_queue = queue.Queue(maxsize=self.max_display_buffer_size)
        self._raw_frame_queue = queue.Queue(maxsize=self.max_display_buffer_size)
        print(
            f"[INFO] Frame queue: maxsize={self.max_display_buffer_size} "
            f"(preroll={self.preroll_target}, multiplier={mult})"
        )

    def _total_frame_queue_size(self) -> int:
        try:
            return int(self.frame_queue.qsize())
        except Exception:
            return 0

    def _spawn_worker_pool(self) -> None:
        """Create persistent workers sharing the single frame queue."""
        self.swapper_autores_dim_by_track.clear()
        for i in range(self.num_threads):
            worker = FrameWorker(
                frame_queue=self.frame_queue,
                main_window=self.main_window,
                worker_id=i,
            )
            worker.start()
            self.worker_threads.append(worker)

    def process_video(self):
        """
        Start video processing.
        This can be either simple playback OR "default-style" recording.
        """
        self._wait_if_async_stop_pending()

        # 1. Guards
        if self.processing or self.is_processing_segments:
            print(
                "[INFO] Processing already in progress (play or segment). Ignoring start request."
            )
            # Reset recording flag so a caller that set it before this guard fires
            # does not leave the application in a state where recording=True but
            # nothing is actually recording.
            if self.recording and not self.is_processing_segments:
                self.recording = False
                video_control_actions.reset_media_buttons(self.main_window)
            return

        if self.file_type != "video":
            print("[WARN] Process video: Only applicable for video files.")
            return

        if not (self.media_capture and self.media_capture.isOpened()):
            # Attempt lazy reopen — the capture may have been released during finalization
            # of a previous recording and the OS file handle not yet fully freed.
            if self.file_type == "video" and self.media_path:
                print(
                    "[INFO] media_capture not open on process_video() entry; attempting reopen..."
                )
                current_slider_pos = self.main_window.videoSeekSlider.value()
                if self._reopen_video_capture(current_slider_pos):
                    print("[INFO] media_capture reopened successfully.")
                else:
                    self.media_capture = None

            if not (self.media_capture and self.media_capture.isOpened()):
                print("[ERROR] Unable to open the video source.")
                self.processing = False
                self.recording = False
                self.is_processing_segments = False
                video_control_actions.reset_media_buttons(self.main_window)
                return

        # 2. Determine source/target FPS (after guards so media_capture is confirmed open)
        src_fps = self.media_capture.get(cv2.CAP_PROP_FPS)
        if src_fps <= 0:
            src_fps = 30.0
        self.recording_source_fps = float(src_fps)

        if self.recording:
            self._preview_fps_cap_active = False
            fps_cap_enabled = bool(
                self.main_window.control.get("OutputFpsCapEnableToggle", False)
            )
            fps_cap_value = float(
                self.main_window.control.get("OutputMaxFpsSlider", 30) or 30
            )
            use_ffmpeg_cap = (
                fps_cap_enabled
                and fps_cap_value > 0
                and self.recording_source_fps > fps_cap_value
            )

            self.fps = fps_cap_value if use_ffmpeg_cap else self.recording_source_fps
            self._used_ffmpeg_cap = use_ffmpeg_cap

            if use_ffmpeg_cap:
                src_frame_count = int(self.media_capture.get(cv2.CAP_PROP_FRAME_COUNT))
                duration_sec = (
                    src_frame_count / self.recording_source_fps
                    if self.recording_source_fps > 0
                    else 0
                )
                if src_frame_count > 0 and duration_sec > 0:
                    output_frames = max(1, int(round(duration_sec * self.fps)))
                    self.max_frame_number = output_frames - 1
                else:
                    print(
                        f"[WARN] FPS cap: could not compute output frame count "
                        f"(src_frame_count={src_frame_count}, "
                        f"recording_source_fps={self.recording_source_fps}). "
                        "Disabling FPS-cap input path and falling back to source FPS."
                    )
                    self._used_ffmpeg_cap = False
                    self.fps = self.recording_source_fps
        else:
            preview_cap_enabled = bool(
                self.main_window.control.get("PreviewFpsCapEnableToggle", False)
            )
            preview_cap_value = float(
                self.main_window.control.get("PreviewMaxFpsSlider", 30) or 30
            )
            self._preview_fps_cap_active = (
                preview_cap_enabled
                and preview_cap_value > 0
                and self.recording_source_fps > preview_cap_value
            )
            self._used_ffmpeg_cap = self._preview_fps_cap_active

            if self._preview_fps_cap_active:
                self.fps = preview_cap_value
                _fps_src = "preview processing cap"
                src_frame_count = int(self.media_capture.get(cv2.CAP_PROP_FRAME_COUNT))
                duration_sec = (
                    src_frame_count / self.recording_source_fps
                    if self.recording_source_fps > 0
                    else 0
                )
                if src_frame_count > 0 and duration_sec > 0:
                    output_frames = max(1, int(round(duration_sec * self.fps)))
                    self.max_frame_number = output_frames - 1
                else:
                    print(
                        "[WARN] Preview FPS cap: could not compute source duration; "
                        "falling back to normal source FPS."
                    )
                    self._preview_fps_cap_active = False
                    self._used_ffmpeg_cap = False
                    self.fps = self.recording_source_fps
                    _fps_src = "container (preview cap fallback)"
            elif self.main_window.control["VideoPlaybackCustomFpsToggle"]:
                self.fps = self.main_window.control["VideoPlaybackCustomFpsSlider"]
                _fps_src = "custom slider"
            else:
                self.fps = self.recording_source_fps
                _fps_src = "container (OpenCV CAP_PROP_FPS)"

            print(
                f"[INFO] Display metronome pacing: {self.fps:.3f} fps "
                f"({1000.0 / float(self.fps):.2f} ms/frame) — source: {_fps_src}. "
                "If preview feels slow or fast vs. the real clip, enable "
                "'VideoPlaybackCustomFpsToggle' and set the target fps."
            )

        mode = "recording (default-style)" if self.recording else "playback"
        print(f"[INFO] Starting video {mode} processing setup...")

        self._ffmpeg_scale_input_active = bool(
            self.file_type == "video"
            and not self._used_ffmpeg_cap
            and self._input_downscale_needed(self._get_target_input_height())
        )

        # 3. Set State Flags
        self.processing = True  # General flag ON
        self.is_processing_segments = False
        self.playback_started = False
        self.stopped_by_error_limit = False  # Reset error limit flag for new processing
        self.tail_pending_stall_start_sec = 0.0
        self.tail_force_finalize_due_to_stall = False
        graphics_view_actions.start_playback_fps_preview_session(self.main_window)

        # Initialize feeder state with the current UI global state
        with self.state_lock:
            self.feeder_parameters = copy.deepcopy(self.main_window.parameters)
            self.feeder_control = copy.deepcopy(self.main_window.control)

        self.sync_feeder_ui_face_flags_from_main_window()
        self.clear_recognition_embedding_cache()

        # Seed global PyTorch/CUDA RNG once per video session from the denoiser seed
        # slider. This ensures reproducible denoiser output for the whole video without
        # resetting the seed on every frame (which would break multi-threaded workers).
        _denoiser_seed = int(
            self.main_window.control.get("DenoiserBaseSeedSlider", 220)
        )
        torch.manual_seed(_denoiser_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(_denoiser_seed)

        # Check if this recording was initiated by the Job Manager
        job_mgr_flag = getattr(self.main_window, "job_manager_initiated_record", False)
        if self.recording and job_mgr_flag:
            self.triggered_by_job_manager = True
            print("[INFO] Detected default-style recording initiated by Job Manager.")
        else:
            self.triggered_by_job_manager = False
        try:
            self.main_window.job_manager_initiated_record = False
        except Exception:
            pass

        # 4. Setup Recording (if applicable)
        if self.recording:
            output_folder = str(
                self.main_window.control.get("OutputMediaFolder", "")
            ).strip()
            if self.main_window.control.get("OutputToTargetLocationToggle", False):
                output_folder = os.path.dirname(str(self.media_path))
            if self.main_window.control.get("ClusterOutputBySourceToggle", False):
                target_face_button = getattr(
                    self.main_window, "cur_selected_target_face_button", None
                )
                assigned_embeddings = (
                    getattr(target_face_button, "assigned_merged_embeddings", None)
                    if target_face_button
                    else None
                )
                embedding_id = (
                    next(iter(assigned_embeddings), None)
                    if assigned_embeddings
                    else None
                )
                embedding_button = (
                    self.main_window.merged_embeddings.get(embedding_id)
                    if embedding_id is not None
                    else None
                )
                embedding_name = (
                    str(getattr(embedding_button, "embedding_name", "")).strip()
                    if embedding_button is not None
                    else ""
                )
                if embedding_name:
                    output_folder = os.path.join(output_folder, embedding_name)
            self.active_output_folder = output_folder
            # Disable UI elements
            if not self.main_window.control["KeepControlsToggle"]:
                layout_actions.disable_all_parameters_and_control_widget(
                    self.main_window
                )

        # 6a. Reset Timers and Containers
        self.start_time = time.perf_counter()
        self.playback_frames_displayed = 0
        self._clear_frames_to_display_and_profiles()

        # 6b. START WORKER POOL
        print(f"[INFO] Starting {self.num_threads} persistent worker thread(s)...")
        self.clear_restorer_infer_cache()
        self._release_sync_preview_worker()
        # Ensure old workers are cleared (from a previous run)
        self.join_and_clear_threads()
        self._join_detection_pipeline_thread()
        self.worker_threads = []
        self._rebuild_frame_queue_from_control()
        # Clear any stale tasks or poison pills left from the previous session.
        # join_and_clear_threads() returns early when worker_threads is empty,
        # so pills from workers that exited via stop_event (not pill consumption)
        # can remain in the queue and kill new workers immediately.
        self._clear_frame_and_raw_queues()
        self._spawn_worker_pool()

        self._start_detection_pipeline_thread()

        # --- 7. AUDIO/VIDEO SYNC LOGIC ---

        # 7a. Get the target frame (slider is in SOURCE-frame space)
        actual_start_frame = self.main_window.videoSeekSlider.value()
        self.live_sound_seek_time = None
        self.is_playing_segments = False
        self._playback_segments = []
        self._playback_segment_end = None
        self._segment_sound_frame = None
        if not self.recording and self.main_window.control.get(
            "VideoPlaybackSegmentsToggle", False
        ):
            snapped = self._snap_playback_segment_start(int(actual_start_frame))
            if snapped is not None:
                actual_start_frame = snapped
                print(
                    "[INFO] Sync: Segment playback active. "
                    f"Snapping to frame {actual_start_frame} "
                    f"(segment {self._playback_segment_index + 1}/"
                    f"{len(self._playback_segments)})."
                )
        if (
            not self.recording
            and self.main_window.liveSoundButton.isChecked()
            and self.main_window.control.get("AccurateAudioVideoSyncToggle", False)
        ):
            src_fps = float(self.recording_source_fps or self.fps or 0.0)
            if src_fps <= 0:
                src_fps = 30.0
            key_frame, key_time = self.resolve_live_preview_start(
                int(actual_start_frame), src_fps
            )
            if self.is_playing_segments and self._playback_segments:
                seg_start = self._playback_segments[self._playback_segment_index][0]
                if key_frame < seg_start:
                    key_frame = int(actual_start_frame)
                    key_time = key_frame / src_fps
            actual_start_frame = key_frame
            self.live_sound_seek_time = key_time
        print(f"[INFO] Sync: Seeking directly to source-frame {actual_start_frame}...")

        # 7b–7c. Read the first frame (OpenCV, FFmpeg FPS-cap, or FFmpeg scaled decode).
        target_height = self._get_target_input_height()
        output_start_frame = actual_start_frame
        if self._used_ffmpeg_cap and self.recording_source_fps > 0 and self.fps > 0:
            output_start_frame = max(0, self.source_to_output_frame(actual_start_frame))

        ffmpeg_first_frame_ok = False
        if self._used_ffmpeg_cap or self._ffmpeg_scale_input_active:
            resample = bool(self._used_ffmpeg_cap)
            stream_fps = float(
                self.fps if resample else (self.recording_source_fps or self.fps)
            )
            start_fn = output_start_frame if resample else actual_start_frame
            if not self._start_recording_ffmpeg_input_stream(
                start_frame=start_fn,
                target_fps=stream_fps,
                target_height=target_height,
                resample_fps=resample,
            ):
                if resample:
                    print("[ERROR] Failed to start FFmpeg FPS-cap input stream.")
                    self.stop_processing()
                    return
                print(
                    "[WARN] FFmpeg scaled decode failed to start; "
                    "falling back to OpenCV resize."
                )
                self._ffmpeg_scale_input_active = False
            else:
                print("[INFO] Sync: Reading first frame from FFmpeg input stream...")
                ret, frame_bgr = self._read_frame_from_ffmpeg_input_stream()
                print(
                    f"[INFO] Sync: Initial FFmpeg stream read complete (Result: {ret})."
                )
                if ret and frame_bgr is not None:
                    self.ffmpeg_input_prefetched_frame = frame_bgr.copy()
                    ffmpeg_first_frame_ok = True
                elif resample:
                    print(
                        "[ERROR] FFmpeg recording input stream produced no first frame."
                    )
                    self.stop_processing()
                    return
                else:
                    print(
                        "[WARN] FFmpeg scaled decode produced no first frame; "
                        "falling back to OpenCV resize."
                    )
                    self._stop_recording_ffmpeg_input_stream()
                    self._ffmpeg_scale_input_active = False

        if not ffmpeg_first_frame_ok:
            print(
                f"[INFO] Sync: Reading frame {actual_start_frame} using locked helper (Target Height: {target_height})..."
            )
            ret, frame_bgr = misc_helpers.read_frame(
                self.media_capture,
                self.media_rotation,
                preview_target_height=target_height,
                seek_to_frame_first=actual_start_frame,
                upscaler=self._input_upscaler(),
            )
            print(f"[INFO] Sync: Initial read complete (Result: {ret}).")

            if not ret:
                fallback_frame = int(
                    misc_helpers.capture_get_prop(
                        self.media_capture, cv2.CAP_PROP_POS_FRAMES
                    )
                )
                fallback_frame_to_try = max(0, fallback_frame - 1)
                print(
                    f"[WARN] Failed initial read for frame {actual_start_frame}. Retrying from frame {fallback_frame_to_try}."
                )
                if fallback_frame_to_try == actual_start_frame:
                    print("[ERROR] Fallback frame is the same. Cannot proceed.")
                    self.stop_processing()
                    return
                print(
                    f"[INFO] Sync: Retrying read for frame {fallback_frame_to_try} using locked helper..."
                )
                ret, frame_bgr = misc_helpers.read_frame(
                    self.media_capture,
                    self.media_rotation,
                    preview_target_height=target_height,
                    seek_to_frame_first=fallback_frame_to_try,
                    upscaler=self._input_upscaler(),
                )
                print(f"[INFO] Sync: Retry read complete (Result: {ret}).")
                if not ret:
                    print(
                        f"[ERROR] Capture failed definitively near frame {actual_start_frame}."
                    )
                    self.stop_processing()
                    return
                actual_start_frame = fallback_frame_to_try

        # 7d. Frame is valid - Store for potential FFmpeg init
        frame_rgb = misc_helpers.bgr_uint8_to_rgb_contiguous(frame_bgr)
        self.current_frame = frame_rgb  # Store for FFmpeg dimensions

        # DELAYED FFMPEG CREATION
        if self.recording:
            if not self.create_ffmpeg_subprocess(output_filename=None):
                print("[ERROR] Failed to start FFmpeg for default-style recording.")
                self.stop_processing()  # Abort the start
                return

        if not self.ffmpeg_input_sp:
            print(
                f"[INFO] Sync: Resetting position to frame {actual_start_frame} for feeder thread..."
            )
            misc_helpers.seek_frame(self.media_capture, actual_start_frame)
            print("[INFO] Sync: Position reset complete.")

        # 7e. Update counters (output frame space when FFmpeg FPS cap is active)
        self._playback_input_end = None
        if self._used_ffmpeg_cap:
            self.next_frame_to_display = output_start_frame
            self.processing_start_frame = actual_start_frame
            self.current_frame_number = output_start_frame
        else:
            self.next_frame_to_display = actual_start_frame
            self.processing_start_frame = actual_start_frame
            self.current_frame_number = actual_start_frame
        self._playback_benchmark_same_frame_active = bool(
            not self.recording
            and self.main_window.control.get("VideoPlaybackBenchSameFrameToggle", False)
        )
        self._benchmark_same_frame_anchor_fn = int(actual_start_frame)
        self._benchmark_same_frame_seq = int(actual_start_frame)
        self._benchmark_same_frame_rgb_cache = None
        if self._playback_benchmark_same_frame_active:
            print(
                "[INFO] Benchmark mismo frame: una decodificación; el pipeline repite el "
                f"frame {self._benchmark_same_frame_anchor_fn} hasta detener reproducción.",
                flush=True,
            )
        self._clear_sequential_detection_feed_state(reset_rr_assignments=False)
        self._audio_sync_last_seek_monotonic = 0.0

        if self.recording:
            self.play_start_time = (
                float(actual_start_frame) / float(self.recording_source_fps)
                if self.recording_source_fps > 0
                else 0.0
            )
            print(
                f"[INFO] Recording audio start time set to: {self.play_start_time:.3f}s (Frame: {actual_start_frame})"
            )
            self._start_recording_journal()
        else:
            self.play_start_time = (
                float(actual_start_frame) / float(self.recording_source_fps)
                if self.recording_source_fps > 0
                else 0.0
            )

        # 7f. Update the slider
        self.main_window.videoSeekSlider.blockSignals(True)
        self.main_window.videoSeekSlider.setValue(actual_start_frame)
        self.main_window.videoSeekSlider.blockSignals(False)

        # --- 8. STARTING THE FEEDER THREAD AND METRONOME ---
        # VP-34: Initialize timing BEFORE starting the metronome to ensure immediate execution.
        self.last_display_schedule_time_sec = time.perf_counter()

        print(
            f"[INFO] Starting feeder thread (Mode: video, Recording: {self.recording})..."
        )
        self.feeder_thread = threading.Thread(target=self._feeder_loop, daemon=True)
        self.feeder_thread.start()

        if self.recording:
            self.max_frames_to_display_size = 8
            # Recording: start the display metronome immediately
            print("[INFO] Recording mode: Starting metronome immediately.")
            self._start_metronome(9999.0, is_first_start=True)
        else:
            if self.main_window.control.get("VideoPlaybackBufferingToggle", False):
                self.max_frames_to_display_size = self.preroll_target + 10
                # Playback: start the preroll monitor
                print(
                    f"[INFO] Playback mode: Waiting for preroll buffer (target: {self.preroll_target} frames)..."
                )

                # Ensure the connection is clean
                try:
                    self.preroll_timer.timeout.disconnect(
                        self._check_preroll_and_start_playback
                    )
                except RuntimeError:
                    pass  # Disconnection failed, which is normal the first time

                self.preroll_timer.timeout.connect(
                    self._check_preroll_and_start_playback
                )
                self.preroll_timer.start(100)
            else:
                self.max_frames_to_display_size = 8
                # Recording: start the display metronome immediately
                print("[INFO] Playback mode.")
                self._start_synchronized_playback()

    def _launch_async_single_frame_worker(
        self, frame_number: int, frame: numpy.ndarray, generation: int
    ):
        worker = FrameWorker(
            frame=frame,
            main_window=self.main_window,
            frame_number=frame_number,
            frame_queue=None,
            is_single_frame=True,
            worker_id=-1,
        )
        worker.preview_generation = generation
        self._current_single_frame_worker = worker
        worker.start()
        return worker

    def _try_start_pending_single_frame_worker(self):
        if self._pending_single_frame_request is None:
            self._single_frame_handoff_timer.stop()
            return

        current_worker = self._current_single_frame_worker
        if current_worker is not None and current_worker.is_alive():
            return
        if is_restorer_loading(self.main_window):
            return

        request = self._pending_single_frame_request
        self._pending_single_frame_request = None
        self._single_frame_handoff_timer.stop()
        self._current_single_frame_worker = None
        self._launch_async_single_frame_worker(
            request["frame_number"],
            request["frame"],
            request["generation"],
        )

    def _cancel_async_single_frame_preview(self) -> None:
        """Stop async scrub-preview workers only (keeps sync C/V worker for reuse)."""
        self._single_frame_request_generation += 1
        self._active_single_frame_request_generation = (
            self._single_frame_request_generation
        )
        self._pending_single_frame_request = None
        self._single_frame_handoff_timer.stop()
        self._fit_on_single_frame_request_generation = None

        worker = self._current_single_frame_worker
        if worker is not None and worker.is_alive():
            worker.stop_event.set()
            worker.join(timeout=2.0)
            if worker.is_alive():
                print("[WARN] Single-frame preview worker did not join gracefully.")
                self._current_single_frame_worker = worker
                return

        self._current_single_frame_worker = None

    def _cancel_single_frame_preview_state(self) -> None:
        """Full preview teardown: async workers + reused sync worker."""
        self._cancel_async_single_frame_preview()
        self._release_sync_preview_worker()

    def clear_restorer_infer_cache(self) -> None:
        """Drop cached primary-restorer tensors (preview blend fast path)."""
        self._restorer_infer_cache = None
        self._secondary_swap_preview_cache = None

    _SYNC_WORKER_GPU_CACHE_ATTRS = (
        "_gabor_kernels_cache",
        "_dynamic_side_mask_cache",
        "_face_restorer_subsample_cache",
        "_color_stats_ema",
        "_gaussian_blur_cache",
        "_resize_cache",
        "_border_mask_128_cache",
    )
    # Smoothing over consecutive frames: the next frame or image shown may be any other.
    _SYNC_WORKER_FRAME_MEMORY_ATTRS = (
        "_restore_eyes_close_ema",
        "_restore_eyes_close_pix_max",
    )

    def _finalize_sync_single_frame_worker(self, worker: "FrameWorker") -> None:
        """Drop what must not reach the next frame after a synchronous preview."""
        for attr in (
            *self._SYNC_WORKER_GPU_CACHE_ATTRS,
            *self._SYNC_WORKER_FRAME_MEMORY_ATTRS,
        ):
            cache = getattr(worker, attr, None)
            if hasattr(cache, "clear"):
                cache.clear()
        if not self.processing and not self.is_processing_segments:
            # A full collection takes ~0.2 s: leave it for when the user stops.
            self.schedule_preview_gpu_cleanup()
            return
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _release_sync_preview_worker(self) -> None:
        # Its caches were already dropped after its last frame.
        self._sync_preview_worker = None

    def schedule_preview_gpu_cleanup(self, delay_ms: int = 800) -> None:
        """Debounce CUDA cache flush after scrub/preview so VRAM does not creep upward."""
        if self.processing or self.is_processing_segments:
            return
        self._preview_gpu_cleanup_timer.start(max(int(delay_ms), 100))

    @Slot()
    def _run_preview_gpu_cleanup(self) -> None:
        if self.processing or self.is_processing_segments:
            return
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _clear_single_frame_preview_caches(self) -> None:
        """
        Invalidate single-frame / seek preview state when switching target media (UI).
        Cancels async single-frame workers and clears seek-peek / legacy preview fields.
        """
        self.clear_restorer_infer_cache()
        self._cancel_single_frame_preview_state()
        if hasattr(self, "_seek_cached_frame"):
            self._seek_cached_frame = None
        for attr in (
            "_last_requested_frame_num",
            "_cached_raw_frame_media_path",
            "_cached_raw_frame_number",
            "_cached_raw_frame_target_height",
            "_cached_raw_frame_bgr",
            "_cached_raw_image_path",
            "_cached_raw_image_target_height",
            "_cached_raw_image_bgr",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)

    def start_frame_worker(
        self,
        frame_number,
        frame,
        is_single_frame=False,
        synchronous=False,
        fit_on_complete: bool = False,
    ):
        """
        Starts a one-shot FrameWorker for a *single frame*.
        This is NOT used by the video pool.
        """
        # Stop any previous single-frame worker before starting a new one.
        # Without this, fast scrubbing spawns concurrent workers that share the same
        # model sessions — TRT inference is not thread-safe and crashes under concurrent
        # calls.  VR180 workers are especially vulnerable because they run for several
        # seconds (multiple face detections + landmark detection + stitching per frame).
        prev = self._current_single_frame_worker

        if synchronous:
            self._pending_single_frame_request = None
            self._single_frame_handoff_timer.stop()
            if prev is not None and prev.is_alive():
                prev.stop_event.set()
                prev.join()
            self._current_single_frame_worker = None
            worker = self._sync_preview_worker
            if worker is None:
                worker = FrameWorker(
                    frame=frame,
                    main_window=self.main_window,
                    frame_number=frame_number,
                    frame_queue=None,
                    is_single_frame=is_single_frame,
                    worker_id=-1,
                )
                self._sync_preview_worker = worker
            else:
                worker.frame = frame
                worker.frame_number = frame_number
                worker.stop_event.clear()
            if fit_on_complete:
                self._fit_on_single_frame_request_generation = 0
            else:
                self._fit_on_single_frame_request_generation = None
            worker.preview_generation = 0
            worker.run()
            self._finalize_sync_single_frame_worker(worker)
            return worker
        else:
            self._single_frame_request_generation += 1
            self._active_single_frame_request_generation = (
                self._single_frame_request_generation
            )
            if fit_on_complete:
                self._fit_on_single_frame_request_generation = (
                    self._single_frame_request_generation
                )
            else:
                self._fit_on_single_frame_request_generation = None
            request = {
                "frame_number": frame_number,
                "frame": frame,
                "generation": self._single_frame_request_generation,
            }
            prev_alive = prev is not None and prev.is_alive()
            if prev_alive or is_restorer_loading(self.main_window):
                if prev_alive:
                    prev.stop_event.set()
                self._pending_single_frame_request = request
                frameworker_delay = max(
                    int(
                        float(
                            self.main_window.control.get(
                                "FrameWorkerDelayDecimalSlider", 0.2
                            )
                        )
                        * 1000
                    ),
                    15,
                )
                self._single_frame_handoff_timer.setInterval(frameworker_delay)
                self._single_frame_handoff_timer.start()
                return prev

            self._pending_single_frame_request = None
            self._current_single_frame_worker = None
            return self._launch_async_single_frame_worker(
                frame_number,
                frame,
                self._single_frame_request_generation,
            )

    def process_current_frame(
        self, synchronous: bool = False, fit_on_complete: bool = False
    ):
        """
        Process the single, currently selected frame (e.g., after seek or for image).
        This is a one-shot operation, not part of the metronome.
        """
        if self.processing or self.is_processing_segments:
            print("[INFO] Stopping active processing to process single frame.")
            if not self.stop_processing():
                print("[WARN] Could not stop active processing cleanly.")

        if not self.media_path or self.file_type is None:
            return None

        # Seed global PyTorch/CUDA RNG from the denoiser seed slider before every
        # single-frame preview. This ensures the seed slider change visibly affects
        # the denoised preview output.
        _denoiser_seed = int(
            self.main_window.control.get("DenoiserBaseSeedSlider", 220)
        )
        torch.manual_seed(_denoiser_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(_denoiser_seed)

        # Set frame number for processing
        if self.file_type == "video":
            self.current_frame_number = self.main_window.videoSeekSlider.value()
        elif self.file_type == "image" or self.file_type in LIVE_STREAM_FILE_TYPES:
            self.current_frame_number = 0

        self.next_frame_to_display = self.current_frame_number

        frame_to_process = None
        read_successful = False

        # --- Determine Input Resolution (Global Resize) ---
        target_height = self._get_target_input_height()

        # --- Read the frame based on file type ---
        if self.file_type == "video" and self.media_capture:
            # Apply target_height for VIDEO (seek + read atomically under capture lock)
            ret, frame_bgr = misc_helpers.read_frame(
                self.media_capture,
                self.media_rotation,
                preview_target_height=target_height,
                seek_to_frame_first=self.current_frame_number,
                upscaler=self._input_upscaler(),
            )

            if ret and frame_bgr is not None:
                frame_to_process = misc_helpers.bgr_uint8_to_rgb_contiguous(frame_bgr)
                read_successful = True
                misc_helpers.seek_frame(self.media_capture, self.current_frame_number)
            else:
                fn = self.current_frame_number
                max_fn = self.max_frame_number
                # Fallback: use the raw frame cached during the last slider seek preview.
                # OpenCV seeks near EOF are unreliable; the slider already read this
                # frame successfully so we can reuse it to avoid a silent no-op.
                if (
                    self._seek_cached_frame is not None
                    and self._seek_cached_frame[0] == fn
                    and self._seek_cached_frame[1] is not None
                ):
                    cached_frame_bgr = self._seek_cached_frame[1]
                    # Apply GlobalInputResize if needed (preview was read at native res)
                    if (
                        target_height is not None
                        and cached_frame_bgr.shape[0] > target_height
                    ):
                        h, w = cached_frame_bgr.shape[:2]
                        scale = target_height / h
                        cached_frame_bgr = cv2.resize(
                            cached_frame_bgr,
                            (int(w * scale), target_height),
                            interpolation=cv2.INTER_AREA,
                        )
                    frame_to_process = misc_helpers.bgr_uint8_to_rgb_contiguous(
                        cached_frame_bgr
                    )
                    read_successful = True
                    misc_helpers.seek_frame(self.media_capture, fn)
                    print(
                        f"[INFO] Using cached slider frame {fn} as fallback for single processing."
                    )
                elif fn >= max_fn - TAIL_TOLERANCE:
                    print(
                        f"[INFO] EOF reached at frame {fn} (reported max={max_fn}), stopping gracefully."
                    )
                    self.current_frame_number = max_fn + 1
                    return None
                else:
                    print(
                        f"[ERROR] Cannot read frame {self.current_frame_number} for single processing!"
                    )
                    self.main_window.last_seek_read_failed = True

        elif self.file_type == "image":
            frame_bgr = misc_helpers.read_image_file(self.media_path)
            if frame_bgr is not None:
                # Apply target_height for IMAGE (Manual resize)
                if target_height is not None and frame_bgr.shape[0] > target_height:
                    h, w = frame_bgr.shape[:2]
                    scale = target_height / h
                    new_w = int(w * scale)
                    frame_bgr = cv2.resize(
                        frame_bgr, (new_w, target_height), interpolation=cv2.INTER_AREA
                    )

                frame_to_process = misc_helpers.bgr_uint8_to_rgb_contiguous(frame_bgr)
                read_successful = True
            else:
                print("[ERROR] Unable to read image file for processing.")

        elif self.file_type in LIVE_STREAM_FILE_TYPES and self.media_capture:
            # DO NOT apply target_height for live capture (native resolution)
            ret, frame_bgr = misc_helpers.read_frame(
                self.media_capture, 0, preview_target_height=None
            )
            if ret and frame_bgr is not None:
                frame_to_process = misc_helpers.bgr_uint8_to_rgb_contiguous(frame_bgr)
                read_successful = True
            else:
                print("[ERROR] Unable to read live capture frame for processing!")

        # --- Process if read was successful ---
        if read_successful and frame_to_process is not None:
            _mp = self.main_window.models_processor
            _vram_trace = bool(getattr(_mp, "_vram_trace_enabled", False))
            if _vram_trace and synchronous:
                _r_before = _mp.device_used_gb()
                _loads_before = _mp._real_model_loads
            _result = self.start_frame_worker(
                self.current_frame_number,
                frame_to_process,
                is_single_frame=True,
                synchronous=synchronous,
                fit_on_complete=fit_on_complete,
            )
            if _vram_trace and synchronous:
                _r_after = _mp.device_used_gb()
                _loads_step = _mp._real_model_loads - _loads_before
                print(
                    f"[VRAM] SINGLE-FRAME step frame={self.current_frame_number}: "
                    f"device_used {_r_before:.2f} -> {_r_after:.2f}GB "
                    f"({_r_after - _r_before:+.2f}GB) | models_loaded_this_step={_loads_step}",
                    flush=True,
                )
            return _result

        return None

    def _wait_if_async_stop_pending(self) -> None:
        """Blocks the caller until a UI-async stop has finished (keeps GUI responsive)."""
        if not self._async_stop_in_progress:
            return
        t = self._heavy_stop_thread
        if t is None or not t.isRunning():
            self._async_stop_in_progress = False
            return
        loop = QEventLoop()
        t.finished.connect(loop.quit)
        loop.exec()

    def _build_stop_context(
        self,
        was_recording_default_style: bool,
        was_processing_segments: bool,
    ) -> Dict[str, Any]:
        """Snapshot UI-derived values on the GUI thread before a background stop runs."""
        return {
            "was_recording_default_style": was_recording_default_style,
            "was_processing_segments": was_processing_segments,
            "video_seek_frame": int(self.main_window.videoSeekSlider.value()),
            "video_seek_max": int(self.main_window.videoSeekSlider.maximum()),
            "next_frame_to_display": int(self.next_frame_to_display),
            "max_frame_number": int(self.max_frame_number),
            "processing_start_frame": int(getattr(self, "processing_start_frame", 0)),
            "_used_ffmpeg_cap": bool(getattr(self, "_used_ffmpeg_cap", False)),
            "recording_source_fps": float(
                getattr(self, "recording_source_fps", 0.0) or 0.0
            ),
            "fps": float(self.fps or 0.0),
            "webcam_index": self.webcam_index,
            "screen_control": copy.deepcopy(self.main_window.control),
        }

    def _stop_phase1_abort_through_release(
        self, *, stop_audio_on_main_thread: bool
    ) -> None:
        """Flags, timers, optional audio, tracker reset, and release capture (feeder unblocks)."""
        # Do this before joining feeder/detection threads. In particular, MuseTalk
        # workers may be waiting on their batch result; delaying stop_event until
        # join_and_clear_threads made a timeline scrub wait through those joins or
        # even the batcher's full timeout.
        with _stop_perf_phase("phase1.signal_workers"):
            self._signal_pool_workers_to_stop()
        self.gpu_memory_update_timer.stop()
        self.preroll_timer.stop()
        pm = getattr(self, "precise_metronome", None)
        if pm is not None:
            with _stop_perf_phase("phase1.metronome_stop"):
                pm.stop()
        with _stop_perf_phase("phase1.decouple_presenter_stop"):
            self._smooth_decouple_stop_presenter()
        if stop_audio_on_main_thread:
            with _stop_perf_phase("phase1.stop_live_sound"):
                self.stop_live_sound()
        with _stop_perf_phase("phase1.reset_tracker"):
            self.main_window.models_processor.face_detectors.reset_tracker()

        print("[INFO] Releasing media capture to unblock feeder thread...")
        if self.media_capture:
            with _stop_perf_phase("phase1.release_capture"):
                misc_helpers.release_capture(self.media_capture)
            self.media_capture = None
        with _stop_perf_phase("phase1.stop_ffmpeg_input_stream"):
            self._stop_recording_ffmpeg_input_stream()

    def _execute_heavy_stop_body(self) -> None:
        """Runs on _HeavyStopThread: audio reap, joins, FFmpeg/temp cleanup, reopen capture."""
        ctx = self._stop_context
        was_recording_default_style = bool(ctx.get("was_recording_default_style"))
        was_processing_segments = bool(ctx.get("was_processing_segments"))
        video_seek_frame = int(ctx.get("video_seek_frame", 0))

        with _stop_perf_phase("heavy.stop_live_sound"):
            self.stop_live_sound()

        print("[INFO] Waiting for feeder thread to complete...")
        with _stop_perf_phase("heavy.join_feeder"):
            if self.feeder_thread and self.feeder_thread.is_alive():
                self.feeder_thread.join(timeout=3.0)
                if self.feeder_thread.is_alive():
                    print(
                        "[WARN] Feeder thread did not join gracefully within 3s timeout."
                    )
        self.feeder_thread = None
        print("[INFO] Feeder thread joined.")

        # Drop pending tasks first: the detection thread may be blocked on a full
        # frame_queue, and joining it before clearing would wait out the timeout.
        with _stop_perf_phase("heavy.clear_queues_and_caches"):
            self._clear_frames_to_display_and_profiles()
            self.clear_recognition_embedding_cache()
            self._seek_cached_frame = None
            self.webcam_frames_to_display.queue.clear()
            self._clear_frame_and_raw_queues()

        with _stop_perf_phase("heavy.join_detection_pipeline"):
            self._join_detection_pipeline_thread()

        print("[INFO] Waiting for worker threads to complete...")
        with _stop_perf_phase("heavy.join_and_clear_threads"):
            self.join_and_clear_threads(
                skip_post_join_gpu_cleanup=self._stop_defer_gpu_gc,
                release_ort_arena=was_recording_default_style,
            )
        with _stop_perf_phase("heavy.clear_restorer_infer_cache"):
            self.clear_restorer_infer_cache()
        print("[INFO] Worker threads joined.")

        if self.recording_sp:
            print("[INFO] Closing and waiting for active FFmpeg subprocess...")
            self._finish_recording_writer(
                discard=not self.keep_unfinished_recording, stall_timeout=5.0
            )
            if self.recording_sp.stdin and not self.recording_sp.stdin.closed:
                try:
                    self.recording_sp.stdin.close()
                except OSError as e:
                    print(f"[WARN] Error closing ffmpeg stdin during abort: {e}")
            try:
                self.recording_sp.wait(timeout=5)
                print("[INFO] FFmpeg subprocess terminated.")
            except subprocess.TimeoutExpired:
                print("[WARN] FFmpeg subprocess did not terminate gracefully, killing.")
                self.recording_sp.kill()
                self.recording_sp.wait()
            except Exception as e:
                print(f"[ERROR] Error waiting for FFmpeg subprocess: {e}")
            self.recording_sp = None

        if was_processing_segments:
            print("[INFO] Cleaning up segment temporary directory due to abort.")
            self._cleanup_temp_dir()
        elif was_recording_default_style:
            if self.keep_unfinished_recording and self._recording_journal is not None:
                print(f"[INFO] Keeping unfinished recording: {self.temp_file}")
                self._release_temp_recording(keep=True)
            else:
                print("[INFO] Cleaning up default-style temporary file due to abort.")
                self._release_temp_recording()

        self.segments_to_process = []
        self.current_segment_index = -1
        self.temp_segment_files = []
        self.current_segment_end_frame = None
        self.last_detected_faces.clear()
        self._smoothed_kps.clear()

        if self.file_type == "video" and self.media_path:
            last_processed = int(ctx.get("next_frame_to_display", video_seek_frame)) - 1
            start_frame = int(ctx.get("processing_start_frame", 0))
            used_cap = bool(ctx.get("_used_ffmpeg_cap", False))
            rec_src_fps = float(ctx.get("recording_source_fps", 0.0) or 0.0)
            out_fps = float(ctx.get("fps", 0.0) or 0.0)
            if used_cap and rec_src_fps > 0 and out_fps > 0:
                last_processed = max(
                    0,
                    round(float(last_processed) * rec_src_fps / out_fps),
                )
            current_slider_pos = max(start_frame, last_processed)
            src_slider_max = int(ctx.get("video_seek_max", current_slider_pos))
            current_slider_pos = min(current_slider_pos, src_slider_max)
            with _stop_perf_phase("heavy.reopen_video_capture"):
                reopened = self._reopen_video_capture(current_slider_pos)
            if reopened:
                if was_recording_default_style or used_cap:
                    self._restore_source_frame_state_after_capture_reopen()
                # Widget writes must happen on the GUI thread (see _stop_finalize).
                self._stop_pending_slider_pos = current_slider_pos
                print(
                    f"[INFO] Video capture re-opened and seeked to {current_slider_pos} after stop."
                )
            else:
                print("[WARN] Failed to re-open media capture after active stop.")
        elif self.file_type == "webcam":
            try:
                wi = int(ctx.get("webcam_index", 0))
                self.media_capture = cv2.VideoCapture(wi)
                if not self.media_capture.isOpened():
                    print("[WARN] Failed to re-open webcam capture after stop.")
                    self.media_capture = None
            except Exception as e:
                print(f"[WARN] Error re-opening webcam capture: {e}")
                self.media_capture = None
        elif self.file_type == "screen":
            try:
                sc = ctx.get("screen_control")
                if mss_available() and isinstance(sc, dict):
                    self.media_capture = create_screen_capture_from_control(sc)
                else:
                    print("[WARN] mss not available; cannot re-open screen capture.")
                    self.media_capture = None
            except Exception as e:
                print(f"[WARN] Error re-opening screen capture: {e}")
                self.media_capture = None

    @Slot()
    def _on_heavy_stop_thread_finished(self) -> None:
        self._async_stop_in_progress = False
        self._heavy_stop_thread = None
        self._stop_finalize_ui_and_metrics()

    def _stop_finalize_ui_and_metrics(self) -> None:
        pending_slider_pos = self._stop_pending_slider_pos
        self._stop_pending_slider_pos = None
        if pending_slider_pos is not None:
            self.main_window.videoSeekSlider.blockSignals(True)
            self.main_window.videoSeekSlider.setValue(pending_slider_pos)
            self.main_window.videoSeekSlider.blockSignals(False)

        with _stop_perf_phase("finalize.enable_all_widgets"):
            layout_actions.enable_all_parameters_and_control_widget(self.main_window)
        video_control_actions.reset_media_buttons(self.main_window)

        if self._stop_defer_gpu_gc:
            # Scrub path: coalesce GC/empty_cache across rapid seeks (debounced),
            # instead of paying it on every stop.
            self.schedule_preview_gpu_cleanup()
        else:

            def _deferred_gpu_cache_flush() -> None:
                # gc.collect() already ran in join_and_clear_threads (off the GUI thread
                # on async stops); a second full collection here only freezes the UI.
                print("[INFO] Clearing GPU Cache.")
                with _stop_perf_phase("finalize.deferred_empty_cache"):
                    try:
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except ImportError:
                        pass
                    except Exception as e:
                        print(f"[WARN] Error clearing Torch cache: {e}")

            QTimer.singleShot(0, _deferred_gpu_cache_flush)

        try:
            with _stop_perf_phase("finalize.disable_virtualcam"):
                self.disable_virtualcam()
        except Exception:
            pass

        with _stop_perf_phase("finalize.compute_play_end"):
            (
                self.play_end_time,
                end_frame_for_calc,
                frames_actually_processed,
                duration,
            ) = self._compute_play_end()
        if duration is not None:
            print(
                f"[INFO] Probed temp video duration during abort: {duration:.3f}s (recorded clip length), "
                f"play_end_time set to {self.play_end_time:.3f}s [media time]."
            )
        else:
            print(
                f"[INFO] Calculated recording end time (frame estimate) during abort: {self.play_end_time:.3f}s (based on frame {end_frame_for_calc})"
            )

        self.end_time = time.perf_counter()
        processing_time_sec = self.end_time - self.start_time

        try:
            start_frame_num = getattr(
                self, "processing_start_frame", end_frame_for_calc
            )
            num_frames_processed = end_frame_for_calc - start_frame_num
            if num_frames_processed < 0:
                num_frames_processed = 0
        except Exception:
            num_frames_processed = 0

        self._log_processing_summary(processing_time_sec, num_frames_processed)
        self.playback_display_start_time = 0.0
        self._used_ffmpeg_cap = False
        self._preview_fps_cap_active = False
        self._ffmpeg_scale_input_active = False
        self.processing_stopped_signal.emit()

    def stop_processing(self, block: bool = True, defer_gpu_gc: bool = False) -> bool:
        """
        General Stop / Abort Function.
        Stops *any* active processing (playback, recording, segments, webcam).

        Args:
            block: If False, plain playback / live-stream stops run heavy cleanup
                (feeder/worker joins, capture reopen, ffplay wait) on a background
                thread so the GUI stays responsive. Recording and multi-segment
                modes always use a fully blocking stop.
            defer_gpu_gc: If True, skip the inline ``gc.collect()`` during the worker
                join and instead schedule the debounced preview GPU cleanup. Used by
                slider scrubbing so rapid seeks coalesce into a single collection
                instead of paying ~130 ms per stop on the GUI thread.

        Returns:
            True if any active processing was stopped or a broken capture was recovered.
        """
        self._stop_defer_gpu_gc = bool(defer_gpu_gc)
        if block:
            self._wait_if_async_stop_pending()
        elif self._async_stop_in_progress:
            return True

        was_active = self.processing or self.is_processing_segments
        was_recording_default_style = self.recording
        was_processing_segments = self.is_processing_segments

        if not was_active:
            # Slider seek / C/V: cancel async scrub workers only — do not destroy the
            # reused sync preview worker (_sync_preview_worker).
            self._cancel_async_single_frame_preview()
            self._stop_recording_ffmpeg_input_stream()
            if self._async_stop_in_progress:
                return False
            if self.file_type == "video" and self.media_path:
                if not self.media_capture or not self.media_capture.isOpened():
                    print(
                        "[INFO] stop_processing: Capture missing/closed while idle. Recovering..."
                    )
                    self._reopen_video_capture(self.main_window.videoSeekSlider.value())
                    video_control_actions.reset_media_buttons(self.main_window)
                    return True
            video_control_actions.reset_media_buttons(self.main_window)
            return False

        allow_ui_async_stop = (
            not block
            and not was_recording_default_style
            and not was_processing_segments
            and self.recording_sp is None
        )

        print("[INFO] Aborting active processing...")
        if was_active:
            graphics_view_actions.reset_playback_fps_preview_session(self.main_window)

        self.processing = False
        self.is_processing_segments = False
        self.is_playing_segments = False
        self._segment_sound_frame = None
        self.live_sound_seek_time = None
        self.recording = False
        self.tail_pending_stall_start_sec = 0.0
        self.tail_force_finalize_due_to_stall = False
        self.triggered_by_job_manager = False
        self._playback_use_wall_clock = False
        self._playback_clock_t0 = 0.0
        self._playback_clock_anchor_frame = 0
        self._playback_clock_wait_first_frame = False
        self._wall_clock_use_audio_file_rate = False
        self._audio_sync_wall_t0 = 0.0
        self._audio_sync_anchor_fn = 0
        self._audio_sync_fps_file = 0.0
        self._audio_sync_rate = 1.0
        self._audio_sync_last_seek_monotonic = 0.0
        self._interactive_playback_seek_pending = None
        self._feeder_deferred_seek_read = None
        self._playback_benchmark_same_frame_active = False
        self._benchmark_same_frame_rgb_cache = None
        self.active_output_folder = ""
        self._cancel_single_frame_preview_state()
        self._reset_preview_frame_generation_state()

        if allow_ui_async_stop:
            self._stop_context = self._build_stop_context(
                was_recording_default_style, was_processing_segments
            )
            self._stop_phase1_abort_through_release(stop_audio_on_main_thread=False)
            self._async_stop_in_progress = True
            thr = _HeavyStopThread(self)
            self._heavy_stop_thread = thr
            thr.finished.connect(
                self._on_heavy_stop_thread_finished,
                Qt.ConnectionType.QueuedConnection,
            )
            thr.start()
            return True

        self._stop_phase1_abort_through_release(stop_audio_on_main_thread=True)

        self._stop_context = self._build_stop_context(
            was_recording_default_style, was_processing_segments
        )
        self._execute_heavy_stop_body()
        self._stop_finalize_ui_and_metrics()

        return True

    def _signal_pool_workers_to_stop(self) -> None:
        """Set worker cancellation events without joining or touching their queues."""
        for thread in self.worker_threads:
            if hasattr(thread, "stop_event") and not thread.stop_event.is_set():
                try:
                    thread.stop_event.set()
                except Exception as e:
                    print(
                        f"[WARN] Error setting stop_event on thread {thread.name}: {e}"
                    )

    def join_and_clear_threads(
        self,
        *,
        skip_post_join_gpu_cleanup: bool = False,
        release_ort_arena: bool = False,
    ):
        """
        Stops and waits for all pool worker threads to finish.
        This function's *only* job is to set events, send pills, and join.
        It does NOT clear the queue.
        """

        def _clear_vr_module_caches() -> None:
            # Drop geometry-keyed VR caches between jobs so coverage/projection
            # changes and resolution switches do not keep large CPU/GPU grids.
            try:
                from app.helpers.vr_utils import clear_feathered_mask_cache

                clear_feathered_mask_cache()
            except Exception:
                pass
            try:
                from app.processors.external.Equirec2Perspec_vr import clear_persp_cache

                clear_persp_cache()
            except Exception:
                pass
            try:
                from app.processors.external.Perspec2Equirec_vr import clear_p2e_caches

                clear_p2e_caches()
            except Exception:
                pass

        active_threads = self.worker_threads
        if not active_threads:
            _clear_vr_module_caches()
            return  # Nothing to do

        print(f"[INFO] Signaling {len(active_threads)} active worker(s) to stop...")

        # 1. Set stop event for all workers in the pool
        self._signal_pool_workers_to_stop()

        # 2. Wake up any workers blocked on queue.get() by sending a "poison pill" (None).
        try:
            with self.frame_queue.mutex:
                self.frame_queue.queue.clear()
        except Exception:
            pass
        for _ in active_threads:
            try:
                self.frame_queue.put(None, block=False)
            except queue.Full:
                pass
            except Exception as e:
                print(f"[WARN] Error putting poison pill in queue: {e}")

        # 3. Join all threads
        for thread in active_threads:
            try:
                if thread.is_alive():
                    with _stop_perf_phase(f"join_workers.{thread.name}"):
                        thread.join(timeout=2.0)
                    if thread.is_alive():
                        print(f"[WARN] Thread {thread.name} did not join gracefully.")
            except Exception as e:
                print(f"[WARN] Error joining thread {thread.name}: {e}")

        # 4. Clear the worker list
        self.worker_threads.clear()
        _clear_vr_module_caches()

        # 5. Release GPU memory held by the now-dead workers (kernel tensors,
        #    FrameEnhancers/FrameEdits helpers, etc.).  CPython's reference-counting
        #    will free them eventually, but calling GC + empty_cache here ensures
        #    VRAM is reclaimed before the next session allocates new workers.
        if not skip_post_join_gpu_cleanup:
            import gc as _gc

            with _stop_perf_phase("join_workers.gc_collect"):
                _gc.collect()
            with _stop_perf_phase("join_workers.empty_cache"):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if release_ort_arena:
            try:
                self.main_window.models_processor.request_ort_arena_shrink()
            except Exception as exc:
                print(f"[WARN] ORT arena shrink was not requested: {exc}")

    @staticmethod
    def _scaled_dimensions_for_height(
        src_width: int, src_height: int, target_height: int
    ) -> tuple[int, int]:
        """Compute aspect-preserving output dimensions with even alignment."""
        if src_width <= 0 or src_height <= 0 or target_height <= 0:
            return src_width, src_height

        out_height = max(2, int(target_height))
        if out_height % 2 != 0:
            out_height += 1

        out_width = max(2, int(round(src_width * (out_height / float(src_height)))))
        if out_width % 2 != 0:
            out_width += 1

        return out_width, out_height

    def _capture_source_size(self) -> tuple[int, int]:
        if not self.media_capture:
            return 0, 0
        try:
            src_w = int(self.media_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            src_h = int(self.media_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        except Exception:
            return 0, 0
        return src_w, src_h

    def _input_downscale_needed(self, target_height: Optional[int]) -> bool:
        src_w, src_h = self._capture_source_size()
        return VideoProcessor._input_downscale_needed_for_source(
            src_w, src_h, target_height
        )

    def _using_ffmpeg_sequential_input(self) -> bool:
        """Feeder reads from the FFmpeg rawvideo pipe (FPS-cap and/or scaled decode)."""
        return bool(
            getattr(self, "_preview_fps_cap_active", False)
            or getattr(self, "_ffmpeg_scale_input_active", False)
            or getattr(self, "_used_ffmpeg_cap", False)
        )

    def _correct_colors(self) -> bool:
        """True unless the user turned Correct SDR Video Colors off."""
        control = getattr(self.main_window, "control", None) or {}
        return bool(control.get("HdVideoColorsToggle", True))

    def _start_recording_ffmpeg_input_stream(
        self,
        start_frame: int,
        target_fps: float,
        target_height: Optional[int],
        *,
        resample_fps: bool = True,
    ) -> bool:
        """Start an FFmpeg rawvideo stream for FPS-cap and/or decode-time downscale."""
        if not self.media_path:
            print("[ERROR] Cannot start FFmpeg input stream: media path is missing.")
            return False

        if target_fps <= 0:
            print("[ERROR] Cannot start FFmpeg input stream: target FPS is invalid.")
            return False

        self._stop_recording_ffmpeg_input_stream()

        src_w, src_h = self._capture_source_size()

        if src_w <= 0 or src_h <= 0:
            print(
                "[ERROR] Cannot start FFmpeg input stream: source dimensions are invalid."
            )
            return False

        out_w, out_h = src_w, src_h
        self._ffmpeg_input_upscale_size = None
        vf_filters: list[str] = []
        if self._correct_colors():
            from app.processors.video_utils.nv_video_codec import (
                has_bt709_colors,
                probe_video_colors,
            )

            if has_bt709_colors(probe_video_colors(str(self.media_path))):
                # Same colors as the other readers for the HD videos without a color tag.
                vf_filters.append("setparams=colorspace=bt709")
        if resample_fps:
            vf_filters.append(f"fps={target_fps:.6f}")

        if target_height and target_height > 0:
            out_w, out_h = self._scaled_dimensions_for_height(
                src_w, src_h, target_height
            )
            if out_h > src_h and self._input_upscaler() is not None:
                self._ffmpeg_input_upscale_size = (out_w, out_h)
                out_w, out_h = src_w, src_h
            elif out_w != src_w or out_h != src_h:
                scale_flags = (
                    "lanczos+accurate_rnd+full_chroma_int"
                    if resample_fps
                    else "fast_bilinear"
                )
                vf_filters.append(f"scale={out_w}:{out_h}:flags={scale_flags}")

        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-fflags",
            "+discardcorrupt",
            "-err_detect",
            "ignore_err",
        ]

        if start_frame > 0 and target_fps > 0:
            start_time_sec = float(start_frame) / float(target_fps)
            args.extend(["-ss", f"{start_time_sec:.6f}"])

        args.extend(
            [
                "-noautorotate",
                "-i",
                str(self.media_path),
                "-an",
                "-sn",
            ]
        )
        if vf_filters:
            args.extend(["-vf", ",".join(vf_filters)])
        args.extend(
            [
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "pipe:1",
            ]
        )

        popen_kw: Dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "bufsize": 10**7,
        }
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            popen_kw["creationflags"] = subprocess.CREATE_NO_WINDOW

        try:
            self.ffmpeg_input_sp = subprocess.Popen(args, **popen_kw)
            self.ffmpeg_input_width = out_w
            self.ffmpeg_input_height = out_h
            if resample_fps:
                self._used_ffmpeg_cap = True
            self.ffmpeg_input_prefetched_frame = None
            if resample_fps:
                stream_kind = "preview" if self._preview_fps_cap_active else "recording"
                print(
                    f"[INFO] {stream_kind.capitalize()} input stream enabled via FFmpeg: "
                    f"{out_w}x{out_h} @ {target_fps:.3f}fps"
                )
            else:
                print(
                    f"[INFO] Scaled input decode via FFmpeg: {src_w}x{src_h} → "
                    f"{out_w}x{out_h} (start frame {start_frame})"
                )
            return True
        except FileNotFoundError:
            print("[ERROR] FFmpeg not found while starting input stream.")
            self.ffmpeg_input_sp = None
            return False
        except Exception as e:
            print(f"[ERROR] Failed to start FFmpeg input stream: {e}")
            self.ffmpeg_input_sp = None
            return False

    def _read_frame_from_ffmpeg_input_stream(
        self,
    ) -> tuple[bool, Optional[numpy.ndarray]]:
        """Read one BGR frame from FFmpeg rawvideo stdout."""
        if self.ffmpeg_input_prefetched_frame is not None:
            frame = self.ffmpeg_input_prefetched_frame
            self.ffmpeg_input_prefetched_frame = None
            return True, frame

        if (
            not self.ffmpeg_input_sp
            or not self.ffmpeg_input_sp.stdout
            or self.ffmpeg_input_width <= 0
            or self.ffmpeg_input_height <= 0
        ):
            return False, None

        frame_size = self.ffmpeg_input_width * self.ffmpeg_input_height * 3
        try:
            raw = self.ffmpeg_input_sp.stdout.read(frame_size)
        except Exception:
            return False, None

        if not raw or len(raw) != frame_size:
            return False, None

        frame = numpy.frombuffer(raw, dtype=numpy.uint8).reshape(
            (self.ffmpeg_input_height, self.ffmpeg_input_width, 3)
        )
        upscale_size = getattr(self, "_ffmpeg_input_upscale_size", None)
        if upscale_size is not None:
            # Turned off since the stream started: keep its size, interpolate.
            frame = (
                self._upscale_input_frame(frame, *upscale_size)
                if self._input_upscaler() is not None
                else cv2.resize(frame, upscale_size, interpolation=cv2.INTER_LANCZOS4)
            )
        else:
            frame = frame.copy()
        if self.media_rotation:
            frame = misc_helpers._apply_frame_rotation(frame, self.media_rotation)
        return True, frame

    def _restart_ffmpeg_sequential_input(
        self, processing_frame: int, target_height: Optional[int]
    ) -> bool:
        """Rebuild the sequential FFmpeg pipe at ``processing_frame`` (FPS-cap or scale)."""
        frame = max(0, int(processing_frame))
        if getattr(self, "_ffmpeg_scale_input_active", False):
            src_fps = float(self.recording_source_fps or self.fps)
            if src_fps <= 0:
                return False
            return self._start_recording_ffmpeg_input_stream(
                start_frame=frame,
                target_fps=src_fps,
                target_height=target_height,
                resample_fps=False,
            )
        if self._preview_fps_cap_active or self._used_ffmpeg_cap:
            if self.fps <= 0:
                return False
            return self._start_recording_ffmpeg_input_stream(
                start_frame=frame,
                target_fps=float(self.fps),
                target_height=target_height,
                resample_fps=True,
            )
        return False

    def _restart_preview_fps_cap_stream(
        self, processing_frame: int, target_height: Optional[int]
    ) -> bool:
        """Seek a sequential FFmpeg preview/scale pipe by rebuilding it."""
        return self._restart_ffmpeg_sequential_input(processing_frame, target_height)

    def _stop_recording_ffmpeg_input_stream(self) -> None:
        """Stop and cleanup an FFmpeg FPS-cap input stream process."""
        proc = self.ffmpeg_input_sp
        if not proc:
            self.ffmpeg_input_width = 0
            self.ffmpeg_input_height = 0
            self.ffmpeg_input_prefetched_frame = None
            return

        # Stop FFmpeg before closing its pipe: close() waits for a read() in progress
        # in the feeder thread, which only returns when FFmpeg sends data or exits.
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass
        except Exception:
            pass

        try:
            if proc.poll() is not None and proc.stdout and not proc.stdout.closed:
                proc.stdout.close()
        except Exception:
            pass

        self.ffmpeg_input_sp = None
        self.ffmpeg_input_width = 0
        self.ffmpeg_input_height = 0
        self.ffmpeg_input_prefetched_frame = None

    def _restore_source_frame_state_after_capture_reopen(self) -> None:
        """Refresh max_frame_number and fps from reopened capture (source space)."""
        try:
            if self.media_capture and self.media_capture.isOpened():
                src_count = int(self.media_capture.get(cv2.CAP_PROP_FRAME_COUNT))
                src_fps_val = self.media_capture.get(cv2.CAP_PROP_FPS)
                if src_count > 0 and src_count - 1 != self.max_frame_number:
                    self.max_frame_number = src_count - 1
                if src_fps_val > 0:
                    self.fps = src_fps_val
        except Exception:
            pass

    def source_to_output_frame(
        self,
        source_frame: int,
        src_fps: float | None = None,
        out_fps: float | None = None,
    ) -> int:
        """Map a source-frame index to output-frame index."""
        try:
            sf = int(source_frame)
        except Exception:
            return 0
        src = (
            float(src_fps)
            if src_fps is not None
            else float(self.recording_source_fps or 0)
        )
        out = float(out_fps) if out_fps is not None else float(self.fps or 0)
        if src <= 0 or out <= 0:
            return sf
        return max(0, round(float(sf) * out / src))

    def output_to_source_frame(
        self,
        output_frame: int,
        src_fps: float | None = None,
        out_fps: float | None = None,
    ) -> int:
        """Map an output-frame index back to source-frame index."""
        try:
            of = int(output_frame)
        except Exception:
            return 0
        src = (
            float(src_fps)
            if src_fps is not None
            else float(self.recording_source_fps or 0)
        )
        out = float(out_fps) if out_fps is not None else float(self.fps or 0)
        if src <= 0 or out <= 0:
            return of
        return max(0, round(float(of) * src / out))

    def _is_draining_tail(self) -> bool:
        """Recording ended (past max) and feeder thread has exited."""
        return (
            bool(self.recording)
            and (self.next_frame_to_display > self.max_frame_number)
            and (self.feeder_thread is not None)
            and (not self.feeder_thread.is_alive())
        )

    def _safe_unfinished_tasks(self) -> int:
        try:
            return int(max(0, getattr(self.frame_queue, "unfinished_tasks", 0)))
        except Exception:
            return 0

    def _handle_tail_drain_wait(self, frame_number_to_display: int) -> bool:
        """Return True if display should wait (frame not ready yet)."""
        if frame_number_to_display in self.frames_to_display:
            self.tail_pending_stall_start_sec = 0.0
            return False

        pending_tasks = self._safe_unfinished_tasks()
        if pending_tasks == 0:
            self.tail_pending_stall_start_sec = 0.0
            return True

        now_sec = time.perf_counter()
        if self.tail_pending_stall_start_sec <= 0.0:
            self.tail_pending_stall_start_sec = now_sec
            return True

        timeout_sec = (
            TAIL_BUSY_STALL_TIMEOUT_SEC
            if any(
                t.is_alive() and getattr(t, "busy", False) for t in self.worker_threads
            )
            else TAIL_PENDING_STALL_TIMEOUT_SEC
        )
        if now_sec - self.tail_pending_stall_start_sec >= timeout_sec:
            self.tail_force_finalize_due_to_stall = True
            self.tail_pending_stall_start_sec = 0.0
            print(
                "[WARN] Tail-drain pending tasks stalled for too long "
                f"({timeout_sec:.1f}s). Forcing finalization."
            )
            return True

        return True

    def _reopen_video_capture(self, seek_frame: int = 0) -> bool:
        """
        Private helper to robustly re-open the video capture.
        Performs up to 3 attempts with a test read to ensure the capture is
        actually functional (not just 'open' according to OpenCV).
        """
        if not self.media_path:
            return False

        for attempt in range(3):
            try:
                print(f"[INFO] Re-opening video capture (attempt {attempt + 1})...")
                # First ensure any existing capture is released
                if self.media_capture:
                    misc_helpers.release_capture(self.media_capture)
                    self.media_capture = None

                # NVDEC when enabled (OpenCV fallback keeps auto-rotation on).
                self.media_capture = misc_helpers.open_video_capture(
                    self.media_path, self.main_window
                )
                if self.media_capture and self.media_capture.isOpened():
                    # PERFORM TEST READ: essential on Windows to detect silent handle failures
                    ret, _ = misc_helpers.read_frame(
                        self.media_capture,
                        self.media_rotation,
                        seek_to_frame_first=seek_frame,
                    )
                    if ret:
                        # Success! Reset counters and seek back to the target frame.
                        self.current_frame_number = seek_frame
                        self.next_frame_to_display = seek_frame
                        # Reopen recovers the capture handle; do not reshuffle
                        # Swap-all-by-random sticky assignments (pause/play).
                        self._clear_sequential_detection_feed_state(
                            reset_rr_assignments=False
                        )
                        misc_helpers.seek_frame(self.media_capture, seek_frame)
                        self.refresh_video_codec_flags()
                        self.reset_av1_scrub_pipeline()
                        print(
                            f"[INFO] Video capture re-opened and verified at frame {seek_frame}."
                        )
                        return True
                    else:
                        print(
                            f"[WARN] Attempt {attempt + 1}: Capture is open but read() failed."
                        )
                        seek_frame = max(0, seek_frame - 1)
                else:
                    print(
                        f"[WARN] Attempt {attempt + 1}: VideoCapture.isOpened() is False."
                    )
            except Exception as e:
                print(f"[WARN] Attempt {attempt + 1}: Exception during re-open: {e}")

            # Cleanup before retry
            if self.media_capture:
                misc_helpers.release_capture(self.media_capture)
                self.media_capture = None
            time.sleep(0.2)

        print("[ERROR] Failed to re-open functional video capture after 3 attempts.")
        return False

    def refresh_video_codec_flags(self) -> None:
        """Set ``is_av1_codec`` from the open capture (for scrub heuristics)."""
        self.is_av1_codec = False
        if self.file_type != "video" or not self.media_capture:
            return
        try:
            fourcc = misc_helpers.capture_get_prop(
                self.media_capture, cv2.CAP_PROP_FOURCC
            )
            tag = misc_helpers.cv_fourcc_to_tag(fourcc)
        except Exception:
            return
        # NVDEC seeks AV1 fast and frame-accurately: no need for the AV1 heuristics.
        self.is_av1_codec = misc_helpers.is_av1_fourcc_tag(
            tag
        ) and not misc_helpers.is_gpu_backed_capture(self.media_capture)

    def reset_av1_scrub_pipeline(self) -> None:
        """Invalidate in-flight AV1 scrub decodes (new clip or capture replaced)."""
        self._av1_scrub_session += 1
        try:
            while True:
                self._av1_scrub_queue.get_nowait()
        except queue.Empty:
            pass

    def enqueue_av1_scrub_preview(self, frame_num: int) -> None:
        """Queue latest frame index for background FFmpeg preview (coalesces under load)."""
        if not self.media_path or self.file_type != "video":
            return
        try:
            self._av1_scrub_queue.put_nowait(frame_num)
        except queue.Full:
            try:
                self._av1_scrub_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._av1_scrub_queue.put_nowait(frame_num)
            except queue.Full:
                pass

        with self._av1_scrub_worker_lock:
            if not self._av1_scrub_worker_running:
                self._av1_scrub_worker_running = True
                threading.Thread(
                    target=self._av1_scrub_worker_loop, daemon=True
                ).start()

    def _av1_scrub_worker_loop(self) -> None:
        while True:
            try:
                fn = self._av1_scrub_queue.get(timeout=2.0)
            except queue.Empty:
                with self._av1_scrub_worker_lock:
                    self._av1_scrub_worker_running = False
                return
            while True:
                try:
                    fn = self._av1_scrub_queue.get_nowait()
                except queue.Empty:
                    break

            sess = self._av1_scrub_session
            path = self.media_path
            fps = float(self.fps or 0.0)
            if not path:
                continue

            ok, bgr = misc_helpers.read_video_frame_ffmpeg_input_seek(
                path, fn, fps, max_height=480
            )
            if sess != self._av1_scrub_session:
                continue
            self._av1_scrub_emitter.frame_ready.emit(fn, bgr if ok else None)

    # --- Utility Methods ---

    def _format_duration(self, total_seconds: float) -> str:
        """
        Converts a duration in seconds to a human-readable string (e.g., 1h 15m 30.55s).

        :param total_seconds: The duration in seconds.
        :return: A formatted string.
        """
        try:
            total_seconds = float(total_seconds)

            hours = int(total_seconds // 3600)
            minutes = int((total_seconds % 3600) // 60)
            seconds = total_seconds % 60

            parts = []
            if hours > 0:
                parts.append(f"{hours}h")
            if minutes > 0 or (hours > 0 and seconds == 0):
                parts.append(f"{minutes}m")

            # Always show seconds
            if hours > 0 or minutes > 0:
                # Show 2 decimal places if we also show hours/minutes
                parts.append(f"{seconds:05.2f}s")
            else:
                # Show 3 decimal places if it's only seconds
                parts.append(f"{seconds:.3f}s")

            return " ".join(parts)
        except Exception:
            # Fallback in case of an error
            return f"{total_seconds:.3f} seconds"

    def _apply_job_timestamp_to_output_name(
        self,
        was_triggered_by_job: bool,
        job_name: Optional[str],
        use_job_name: bool,
        output_file_name: Optional[str],
    ) -> tuple[Optional[str], Optional[str]]:
        """Appends the standard output timestamp to job-driven names."""
        if not was_triggered_by_job:
            return job_name, output_file_name

        timestamp = datetime.now().strftime(r"%Y_%m_%d_%H_%M_%S")
        if use_job_name and job_name:
            job_name = f"{job_name}_{timestamp}"
        elif output_file_name:
            output_file_name = f"{output_file_name}_{timestamp}"

        return job_name, output_file_name

    def _log_processing_summary(
        self, processing_time_sec: float, num_frames_processed: int
    ):
        """
        Calculates and prints the final processing time and average FPS.
        Uses the actual display duration for FPS calculation if playback occurred.
        """

        # 1. Print formatted duration (overall processing time)
        formatted_duration = self._format_duration(processing_time_sec)
        print(f"\n[INFO] Processing completed in {formatted_duration}")

        # 2. Calculate and print FPS (based on actual display time)
        display_duration_sec = 0.0
        # Check if playback actually started displaying frames
        if (
            self.playback_display_start_time > 0
            and self.end_time > self.playback_display_start_time
        ):
            display_duration_sec = self.end_time - self.playback_display_start_time
            print(
                f"[INFO] (Actual display duration: {self._format_duration(display_duration_sec)})"
            )
        else:
            # Playback might have stopped during preroll or it was a recording-only task
            # Use the overall time, but mention it includes setup/buffering
            display_duration_sec = processing_time_sec
            if (
                self.start_time != self.playback_display_start_time
            ):  # Check if display never started
                print(
                    "[INFO] (Note: FPS calculation includes initial buffering/setup time)"
                )

        try:
            # Prefer frames actually painted (preview metronome); timeline span inflates FPS
            # when wall-clock catch-up skips many indices in one tick.
            frames_for_fps = (
                self.playback_frames_displayed
                if self.playback_frames_displayed > 0
                else num_frames_processed
            )
            if (
                display_duration_sec > 0.01 and frames_for_fps > 0
            ):  # Use a small threshold for duration
                avg_fps = frames_for_fps / display_duration_sec
                label = (
                    "Average Display FPS (frames painted)"
                    if self.playback_frames_displayed > 0
                    else "Average Display FPS (timeline span)"
                )
                print(f"[INFO] {label}: {avg_fps:.2f}\n")
            elif frames_for_fps > 0:
                print(
                    "[WARN] Display duration too short to calculate meaningful FPS.\n"
                )
            else:
                print(
                    "[WARN] No frames were displayed or duration was zero, cannot calculate FPS.\n"
                )
        except Exception as e:
            print(f"[WARN] Could not calculate average FPS: {e}\n")

    # --- FFmpeg and Finalization ---

    @staticmethod
    def _parse_ffprobe_fps(rate_text: Any) -> float | None:
        """Parse ffprobe frame-rate strings such as "30000/1001" safely."""
        if rate_text is None:
            return None
        try:
            text = str(rate_text).strip()
            if not text:
                return None
            if "/" in text:
                num_s, den_s = text.split("/", 1)
                num = float(num_s)
                den = float(den_s)
                if den == 0:
                    return None
                value = num / den
            else:
                value = float(text)
            return value if value > 0 else None
        except Exception:
            return None

    def _probe_source_video_metrics(self, file_path: str) -> Dict[str, Any] | None:
        """Probe source video metrics needed for quality matching.

        Returns a dictionary with keys: bit_rate, width, height, fps.
        """
        if not file_path or not os.path.isfile(file_path):
            return None

        try:
            import json

            args = [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_type,codec_name,width,height,bit_rate,avg_frame_rate,r_frame_rate:format=bit_rate",
                file_path,
            ]
            result = subprocess.run(args, capture_output=True, text=True, timeout=30)
            if result.returncode != 0:
                return None

            probe_data = json.loads(result.stdout)
            video_stream = next(
                (
                    s
                    for s in probe_data.get("streams", [])
                    if s.get("codec_type") == "video"
                ),
                None,
            )
            if not isinstance(video_stream, dict):
                return None

            width = int(video_stream.get("width") or 0)
            height = int(video_stream.get("height") or 0)

            bit_rate_raw = video_stream.get("bit_rate")
            if not bit_rate_raw:
                bit_rate_raw = probe_data.get("format", {}).get("bit_rate")
            bit_rate = float(bit_rate_raw) if bit_rate_raw else 0.0

            fps = self._parse_ffprobe_fps(video_stream.get("avg_frame_rate"))
            if not fps:
                fps = self._parse_ffprobe_fps(video_stream.get("r_frame_rate"))

            if width <= 0 or height <= 0 or not fps or bit_rate <= 0:
                return None

            return {
                "bit_rate": bit_rate,
                "width": float(width),
                "height": float(height),
                "fps": float(fps),
                "codec_name": str(video_stream.get("codec_name") or "").lower(),
            }
        except Exception:
            return None

    @staticmethod
    def _source_codec_to_hevc_factor(codec_name: str) -> float:
        """Map source codec efficiency relative to HEVC for quality matching."""
        codec = (codec_name or "").lower()
        if codec in {"hevc", "h265"}:
            return 1.00
        if codec in {"h264", "avc"}:
            return 0.78
        if codec == "av1":
            return 1.28
        if codec == "vp9":
            return 1.18
        if codec in {"mpeg2video", "mpeg4", "msmpeg4v3"}:
            return 0.68
        # Unknown codecs: use a conservative middle-ground.
        return 0.90

    def _get_adaptive_recording_quality(
        self,
        control: Mapping[str, Any],
        quality_value: int,
        output_width: int,
        output_height: int,
        source_metrics: Mapping[str, Any] | None = None,
        output_fps: float | None = None,
    ) -> int:
        """Auto-compute CQ/CRF from source metrics to keep perceived quality close.

        When auto-match is enabled, this method computes an absolute target quality
        from source bitrate density instead of applying a small delta to the manual
        slider value. This keeps behavior robust even if manual FFQualitySlider is
        set to an unreasonable value.
        """
        if not (
            bool(control.get("FFMpegOptionsToggle", False))
            and bool(control.get("FFAutoMatchSourceQualityToggle", False))
        ):
            return quality_value

        if source_metrics is None:
            source_metrics = self._probe_source_video_metrics(self.media_path or "")
        if not source_metrics:
            print(
                "[INFO] Source-quality auto match enabled, but probe failed. Using manual Quality unchanged."
            )
            return quality_value

        src_w = max(1.0, source_metrics["width"])
        src_h = max(1.0, source_metrics["height"])
        src_fps = max(0.001, source_metrics["fps"])
        src_bitrate = max(1.0, source_metrics["bit_rate"])
        src_codec = str(source_metrics.get("codec_name", "") or "").lower()
        out_fps = float(output_fps) if output_fps and output_fps > 0 else src_fps

        # Bits-per-pixel-per-frame (bpppf) is a lightweight content/quality proxy.
        src_bpppf = src_bitrate / (src_w * src_h * src_fps)

        src_pixels = src_w * src_h
        out_pixels = float(max(1, output_width) * max(1, output_height))
        scale_ratio = out_pixels / src_pixels

        # Convert source density to a HEVC-equivalent density baseline.
        codec_factor = self._source_codec_to_hevc_factor(src_codec)
        target_bpppf = src_bpppf * codec_factor

        # Temporal adjustment for output fps changes. Keep it intentionally gentle
        # so fps differences do not dominate quality estimation.
        temporal_ratio = max(0.5, min(2.0, out_fps / src_fps))
        target_bpppf *= temporal_ratio**0.35

        # Resolution-aware density adjustment:
        # - Upscale: allow more density to preserve restored detail.
        # - Downscale: allow less density to avoid wasting bits.
        if scale_ratio > 1.0:
            up_steps = math.log2(scale_ratio)
            target_bpppf *= min(1.35, 1.0 + 0.15 * up_steps)
        elif scale_ratio < 1.0:
            down_steps = math.log2(1.0 / max(scale_ratio, 1e-6))
            target_bpppf *= max(0.70, 1.0 - 0.20 * down_steps)

        # Map target bpppf to an absolute CQ/CRF target (lower is higher quality).
        # Tuned to stay in a practical range for SDR NVENC CQ and HDR x265 CRF.
        if target_bpppf >= 0.25:
            auto_quality = 14
        elif target_bpppf >= 0.16:
            auto_quality = 16
        elif target_bpppf >= 0.11:
            auto_quality = 18
        elif target_bpppf >= 0.08:
            auto_quality = 20
        elif target_bpppf >= 0.055:
            auto_quality = 22
        elif target_bpppf >= 0.038:
            auto_quality = 24
        elif target_bpppf >= 0.028:
            auto_quality = 26
        elif target_bpppf >= 0.020:
            auto_quality = 28
        elif target_bpppf >= 0.014:
            auto_quality = 30
        else:
            auto_quality = 33

        adapted_quality = max(12, min(36, int(auto_quality)))

        print(
            "[INFO] Source-quality auto match: "
            f"source={src_w:.0f}x{src_h:.0f}@{src_fps:.3f} "
            f"codec={src_codec or 'unknown'} bitrate={src_bitrate / 1_000_000:.3f}Mbps "
            f"src_bpppf={src_bpppf:.5f} target_bpppf={target_bpppf:.5f} "
            f"out_fps={out_fps:.3f} temporal_ratio={temporal_ratio:.3f}, "
            f"manual_quality={quality_value} auto_quality={adapted_quality}"
        )
        return adapted_quality

    @staticmethod
    def _pad_audio_to_video_args(duration_sec: float) -> list[str]:
        """FFmpeg output args that keep every video frame when muxing source audio.

        ``-shortest`` alone cuts the video where the audio ends, so the audio is first
        padded with silence up to the video duration. Needs an audio encoder (not copy).
        """
        return ["-af", f"apad=whole_dur={max(0.0, duration_sec):.6f}", "-shortest"]

    def create_ffmpeg_subprocess(self, output_filename: str):
        """
        Creates the FFmpeg subprocess for recording.
        This is a merged function used by both default-style and multi-segment recording.

        :param output_filename: The direct output path. If None, it's default-style
                                recording and a temp file will be generated.
        """
        control = self.main_window.control.copy()
        is_segment = output_filename is not None

        # 1. Guards
        if (
            not isinstance(self.current_frame, numpy.ndarray)
            or self.current_frame.size == 0
        ):
            print("[ERROR] Current frame invalid. Cannot get dimensions.")
            return False
        if not self.media_path or not Path(self.media_path).is_file():
            print("[ERROR] Original media path invalid.")
            return False
        if self.fps <= 0:
            print("[ERROR] Invalid FPS.")
            return False

        start_time_sec = 0.0
        end_time_sec = 0.0

        if is_segment:
            if self.current_segment_index < 0 or self.current_segment_index >= len(
                self.segments_to_process
            ):
                print(f"[ERROR] Invalid segment index {self.current_segment_index}.")
                return False
            start_frame, end_frame = self.segments_to_process[
                self.current_segment_index
            ]
            start_time_sec = start_frame / self.fps
            # end_frame is included, so its audio lasts until the next frame starts.
            end_time_sec = (end_frame + 1) / self.fps

        # 2. Frame Dimensions
        frame_height, frame_width, _ = self.current_frame.shape
        # VP-28: Apply enhancer dimension scaling for BOTH segment and default recording modes.
        if control["FrameEnhancerEnableToggle"]:
            if control["FrameEnhancerTypeSelection"] in (
                "RealEsrgan-x2-Plus",
                "BSRGan-x2",
            ):
                frame_height = frame_height * 2
                frame_width = frame_width * 2
            elif control["FrameEnhancerTypeSelection"] in (
                "RealEsrgan-x4-Plus",
                "BSRGan-x4",
                "UltraSharp-x4",
                "UltraMix-x4",
                "SPAN-4x",
                "SPAN-F-4x",
                "RealEsr-General-x4v3",
            ):
                frame_height = frame_height * 4
                frame_width = frame_width * 4

        from app.processors.pytorch_extras.pipeline_upscaler.scale import (
            pipeline_upscaler_output_dims,
        )

        frame_height, frame_width = pipeline_upscaler_output_dims(
            control, frame_height=frame_height, frame_width=frame_width
        )

        # PERF-018: optional record resolution ≠ pipeline output (after enhancer mult)
        frame_height, frame_width = (
            VideoProcessor.apply_record_output_resize_decouple_to_dims(
                control, frame_height=frame_height, frame_width=frame_width
            )
        )

        # Calculate downscale dimensions
        frame_height_down = frame_height
        frame_width_down = frame_width
        if control["FrameEnhancerDownToggle"]:
            if frame_width != 1920 or frame_height != 1080:
                frame_width_down_mult = frame_width / 1920
                # VP-27: Force even dimensions — most video codecs (h264/hevc) require
                # width and height to be multiples of 2.
                frame_height_down = math.ceil(frame_height / frame_width_down_mult) & ~1
                frame_width_down = 1920
            else:
                print("[WARN] Already 1920*1080")

        # 3. Output File Path and Logging
        if is_segment:
            segment_num = self.current_segment_index + 1
            print(
                f"[INFO] Creating FFmpeg (Segment {segment_num}): Video Dim={frame_width}x{frame_height}, FPS={self.fps}, Output='{output_filename}'"
            )
            print(
                f"[INFO] Audio Segment: Start={start_time_sec:.3f}s, End={end_time_sec:.3f}s (Frames {start_frame}-{end_frame})"
            )

            if Path(output_filename).is_file():
                try:
                    os.remove(output_filename)
                except OSError as e:
                    print(
                        f"[WARN] Could not remove existing segment file {output_filename}: {e}"
                    )
        else:
            # Default-style: create a unique temp file
            date_and_time = datetime.now().strftime(r"%Y_%m_%d_%H_%M_%S")
            try:
                base_temp_dir = os.path.join(os.getcwd(), "temp_files", "default")
                os.makedirs(base_temp_dir, exist_ok=True)

                # Clean up orphaned temp files from previous crashed sessions.
                # These are left behind when the application exits uncleanly during
                # a recording.  Only remove files older than 24 hours to avoid
                # accidentally deleting files from a recording that is still active
                # in another instance.
                try:
                    _cutoff = time.time() - 86400  # 24 hours
                    for _stale in Path(base_temp_dir).glob("temp_output_*.mp4"):
                        try:
                            if (
                                _stale.stat().st_mtime < _cutoff
                                and not recording_recovery.is_recoverable(_stale)
                            ):
                                _stale.unlink()
                                print(f"[INFO] Removed stale temp file: {_stale.name}")
                        except OSError:
                            pass

                    _stale_audio_dir = Path(base_temp_dir) / "temp_audio"
                    if _stale_audio_dir.is_dir():
                        for _stale_audio_file in _stale_audio_dir.iterdir():
                            try:
                                if _stale_audio_file.stat().st_mtime < _cutoff:
                                    if _stale_audio_file.is_dir():
                                        shutil.rmtree(
                                            _stale_audio_file, ignore_errors=True
                                        )
                                    else:
                                        _stale_audio_file.unlink()
                                    print(
                                        f"[INFO] Removed stale temp audio artifact: {_stale_audio_file.name}"
                                    )
                            except OSError:
                                pass

                        try:
                            next(_stale_audio_dir.iterdir())
                        except StopIteration:
                            try:
                                _stale_audio_dir.rmdir()
                                print("[INFO] Removed empty stale temp audio directory")
                            except OSError:
                                pass
                except Exception:
                    pass  # Non-critical; never block recording startup

                self.temp_file = os.path.join(
                    base_temp_dir, f"temp_output_{date_and_time}.mp4"
                )
                print(f"[INFO] Default temp file will be created at: {self.temp_file}")
            except Exception as e:
                print(f"[ERROR] Failed to create temporary directory/file path: {e}")
                self.temp_file = f"temp_output_{date_and_time}.mp4"
                print(
                    f"[WARN] Falling back to local directory for temp file: {self.temp_file}"
                )

            print(
                f"[INFO] Creating FFmpeg : Video Dim={frame_width}x{frame_height}, FPS={self.fps}, Temp Output='{self.temp_file}'"
            )

            if Path(self.temp_file).is_file():
                try:
                    os.remove(self.temp_file)
                except OSError as e:
                    print(
                        f"[WARN] Could not remove existing temp file {self.temp_file}: {e}"
                    )

        # 4. Build FFmpeg Arguments
        hdrpreset = control["FFPresetsHDRSelection"]
        sdrpreset = control["FFPresetsSDRSelection"]
        ffquality = int(control["FFQualitySlider"])
        ffspatial = int(control["FFSpatialAQToggle"])
        fftemporal = int(control["FFTemporalAQToggle"])

        output_width_for_quality = (
            frame_width_down if control["FrameEnhancerDownToggle"] else frame_width
        )
        output_height_for_quality = (
            frame_height_down if control["FrameEnhancerDownToggle"] else frame_height
        )

        source_metrics: Mapping[str, Any] | None = None
        if bool(control.get("FFAutoMatchSourceQualityToggle", False)):
            media_path = self.media_path or ""
            source_metrics_cache = getattr(self, "_source_metrics_cache", None)
            if source_metrics_cache is None:
                source_metrics_cache = {}
                setattr(self, "_source_metrics_cache", source_metrics_cache)
            source_metrics = source_metrics_cache.get(media_path)
            if source_metrics is None:
                source_metrics = self._probe_source_video_metrics(media_path)
                source_metrics_cache[media_path] = source_metrics

        ffquality = self._get_adaptive_recording_quality(
            control,
            ffquality,
            output_width_for_quality,
            output_height_for_quality,
            source_metrics=source_metrics,
            output_fps=self.fps,
        )

        # Base args: read raw video from stdin.
        # VP-12: Frames written to stdin are in BGR24 byte order.
        # FrameWorker returns numpy arrays in BGR channel order (OpenCV convention).
        # display_next_frame writes bytes after optional PERF-018 Lanczos resize to -s.
        # Pixel format MUST remain "bgr24" to match the raw bytes.
        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",  # The processed frame from FrameWorker is BGR
            "-s",
            f"{frame_width}x{frame_height}",
            "-r",
            str(self.fps),
            "-i",
            "pipe:0",  # Read from stdin
        ]

        if is_segment:
            # For segments, add the audio source and time limits
            args.extend(
                [
                    "-ss",
                    str(start_time_sec),
                    "-to",
                    str(end_time_sec),
                    "-i",
                    self.media_path,
                    "-map",
                    "0:v:0",  # Map video from stdin
                    "-map",
                    "1:a:0?",  # Map audio from media_path (if exists)
                    "-c:a",
                    "aac",
                    *VideoProcessor._pad_audio_to_video_args(
                        end_time_sec - start_time_sec
                    ),
                ]
            )

        # Video codec args
        if control["HDREncodeToggle"]:
            # HDR uses X265
            args.extend(
                [
                    "-c:v",
                    "libx265",
                    "-profile:v",
                    "main10",
                    "-preset",
                    str(hdrpreset),
                    "-pix_fmt",
                    "yuv420p10le",
                    "-x265-params",
                    f"crf={ffquality}:vbv-bufsize=10000:vbv-maxrate=10000:selective-sao=0:no-sao=1:strong-intra-smoothing=0:rect=0:aq-mode={ffspatial}:t-aq={fftemporal}:hdr-opt=1:repeat-headers=1:colorprim=bt2020:range=limited:transfer=smpte2084:colormatrix=bt2020nc:master-display='G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1)':max-cll=1000,400",
                ]
            )
        else:
            # NVENC for SDR
            args.extend(
                [
                    "-c:v",
                    "hevc_nvenc",
                    "-preset",
                    str(sdrpreset),
                    "-profile:v",
                    "main10",
                    "-cq",
                    str(ffquality),
                    "-pix_fmt",
                    "yuv420p10le",
                    # Not only a tag: FFmpeg converts the picture to this matrix.
                    "-colorspace",
                    "bt709",
                    "-color_primaries",
                    "bt709",
                    "-color_trc",
                    "bt709",
                    "-spatial-aq",
                    str(ffspatial),
                    "-temporal-aq",
                    str(fftemporal),
                    "-tier",
                    "high",
                    "-tag:v",
                    "hvc1",
                ]
            )

        target_matrix = "bt2020" if control["HDREncodeToggle"] else "bt709"
        scale_params = f"in_range=pc:out_range=tv:out_color_matrix={target_matrix}"
        # Without it, the frames say "unknown" and the options of the encoder are lost.
        color_tags = (
            ""
            if control["HDREncodeToggle"]
            else ",setparams=color_primaries=bt709:color_trc=bt709"
        )

        if control["FrameEnhancerDownToggle"]:
            args.extend(
                [
                    "-vf",
                    f"scale={frame_width_down}x{frame_height_down}:{scale_params}:flags=lanczos+accurate_rnd+full_chroma_int{color_tags}",
                ]
            )
        else:
            args.extend(
                [
                    "-vf",
                    f"scale={scale_params}{color_tags}",
                ]
            )

        args.extend(key_frame_args(control, self.fps))

        # Output file
        if is_segment:
            args.extend([output_filename])
        else:
            args.extend([*recording_recovery.FRAGMENTED_MP4_ARGS, self.temp_file])

        # 5. Start Subprocess
        try:
            self.recording_sp = subprocess.Popen(
                args, stdin=subprocess.PIPE, bufsize=-1
            )
            # reset write counters each time we start a new FFmpeg session
            self.frames_written = 0
            self.last_displayed_frame = None
            self._recording_writer = RecordingWriter(
                self.recording_sp,
                f"segment {segment_num}" if is_segment else "recording",
            )
            return True
        except FileNotFoundError:
            print(
                "[ERROR] FFmpeg command not found. Ensure FFmpeg is installed and in system PATH."
            )
            self.main_window.display_messagebox_signal.emit(
                "FFmpeg Error", "FFmpeg command not found.", self.main_window
            )
            return False
        except Exception as e:
            print(f"[ERROR] Failed to start FFmpeg subprocess : {e}")
            if is_segment:
                self.main_window.display_messagebox_signal.emit(
                    "FFmpeg Error",
                    f"Failed to start FFmpeg for segment {segment_num}:\n{e}",
                    self.main_window,
                )
            else:
                self.main_window.display_messagebox_signal.emit(
                    "FFmpeg Error", f"Failed to start FFmpeg:\n{e}", self.main_window
                )
            return False

    def _identify_frame_segments(self, actual_end_frame: int) -> List[Tuple[int, int]]:
        """
        Identify all continuous segments of successfully processed frames.
        Returns a list of (start_frame, end_frame) tuples, using absolute frame
        numbers from the original media.  When recording began partway through
        the source the first segment needs to start at ``self.processing_start_frame``
        rather than zero.

        Args:
            actual_end_frame: The actual last frame that was recorded (0-based,
                              absolute index in source)

        Example: if recording started at frame 100 and frames 150, 175 were
        skipped in a 200-frame video:
        Returns: [(100, 149), (151, 174), (176, 199)]
        """
        # Determine the first frame we actually processed (may be >0 if we
        # sought).  Default to 0 for standard playback/recordings that start
        # at the beginning.
        start_frame = getattr(self, "processing_start_frame", 0) or 0

        if not self.skipped_frames:
            # No skipped frames - single segment from start_frame to end
            return [(start_frame, actual_end_frame)]

        # Sort skipped frames and ignore any that occur before start_frame
        sorted_skipped = [f for f in sorted(self.skipped_frames) if f >= start_frame]
        segments = []
        segment_start = start_frame

        for skipped_frame in sorted_skipped:
            if skipped_frame > segment_start:
                # Frames from segment_start to skipped_frame-1 are successful
                segment_end = skipped_frame - 1
                if segment_start <= segment_end:
                    segments.append((segment_start, segment_end))
            # Next segment starts after the skipped frame
            segment_start = skipped_frame + 1

        # Add final segment if there are frames after the last skipped frame
        if segment_start <= actual_end_frame:
            segments.append((segment_start, actual_end_frame))

        # summary only; detailed segment listings are rarely needed and can
        # clutter the console.  If fuller diagnostics are required the
        # developer can re-enable by inspecting `self.skipped_frames` directly.
        print(f"[INFO] Identified {len(segments)} continuous frame segment(s)")

        return segments

    def _get_issue_scan_ranges(self) -> List[Tuple[int, int]]:
        """Return the frame ranges that a scan should inspect."""
        max_frame = int(self.max_frame_number)
        scan_ranges: List[Tuple[int, int]] = []
        open_start_frame: Optional[int] = None

        for start_frame, end_frame in self.main_window.job_marker_pairs:
            if start_frame is None:
                continue
            normalized_start = int(start_frame)
            if end_frame is None:
                open_start_frame = normalized_start
                continue

            normalized_end = int(end_frame)
            if normalized_end >= normalized_start:
                scan_ranges.append((normalized_start, normalized_end))

        if open_start_frame is not None and open_start_frame <= max_frame:
            scan_ranges.append((open_start_frame, max_frame))

        if scan_ranges:
            return misc_helpers.normalize_issue_scan_ranges(scan_ranges)

        return [(0, max_frame)]

    def describe_issue_scan_scope(
        self, scan_ranges: Optional[List[Tuple[int, int]]] = None
    ) -> str:
        """Return a short human-readable description of the current scan scope."""
        scan_ranges = scan_ranges or self._get_issue_scan_ranges()
        max_frame = int(self.max_frame_number)
        if not getattr(self.main_window, "job_marker_pairs", []):
            return "Scanning full clip"
        if scan_ranges == [(0, max_frame)]:
            return "Scanning full clip"

        open_start_frames = [
            int(start_frame)
            for start_frame, end_frame in self.main_window.job_marker_pairs
            if start_frame is not None and end_frame is None
        ]
        has_open_start = bool(open_start_frames)
        open_start_frame = min(open_start_frames) if open_start_frames else None

        if len(scan_ranges) == 1:
            start_frame, end_frame = scan_ranges[0]
            if (
                has_open_start
                and end_frame == max_frame
                and open_start_frame is not None
            ):
                if start_frame < open_start_frame:
                    return f"Scanning 1 marked range and record start frame {open_start_frame} to end"
                if open_start_frame > 0:
                    return f"Scanning from record start frame {open_start_frame}"
            return "Scanning 1 marked range"

        effective_complete_segments = len(scan_ranges)
        effective_open_start_frame: Optional[int] = None
        if (
            has_open_start
            and scan_ranges[-1][1] == max_frame
            and open_start_frame is not None
        ):
            effective_open_start_frame = open_start_frame
            effective_complete_segments -= 1

        if effective_complete_segments and effective_open_start_frame is not None:
            range_label = "range" if effective_complete_segments == 1 else "ranges"
            return (
                f"Scanning {effective_complete_segments} marked {range_label} "
                f"and record start frame {effective_open_start_frame} to end"
            )
        if effective_complete_segments:
            range_label = "range" if effective_complete_segments == 1 else "ranges"
            return f"Scanning {effective_complete_segments} marked {range_label}"
        if effective_open_start_frame is not None:
            return f"Scanning from record start frame {effective_open_start_frame}"
        return "Scanning full clip"

    @staticmethod
    def _compute_longest_issue_run(issue_frames: list[int]) -> int:
        longest_issue_run = 0
        current_run = 0
        previous_frame = None
        for frame_number in sorted(set(issue_frames)):
            if previous_frame is not None and frame_number == previous_frame + 1:
                current_run += 1
            else:
                current_run = 1
            longest_issue_run = max(longest_issue_run, current_run)
            previous_frame = frame_number
        return longest_issue_run

    @staticmethod
    def get_issue_scan_unavailable_reason(
        live_control: dict,
        scan_ranges: List[Tuple[int, int]],
        markers: Optional[dict] = None,
        *,
        fallback_control: Optional[dict] = None,
    ) -> Optional[str]:
        """Return a short message if issue scan cannot run, else ``None``."""
        markers = markers or {}
        base = {**(fallback_control or {}), **(live_control or {})}
        msg = "Issue scans are not supported while VR180 mode is enabled."

        def _vr180_at_frame(frame: int) -> bool:
            st = dict(base)
            for mf in sorted(int(x) for x in markers.keys()):
                if mf > frame:
                    break
                md = markers.get(mf) or {}
                c = md.get("control") if isinstance(md, dict) else None
                if isinstance(c, dict) and "VR180ModeEnableToggle" in c:
                    st["VR180ModeEnableToggle"] = c["VR180ModeEnableToggle"]
            return bool(st.get("VR180ModeEnableToggle", False))

        for start_frame, end_frame in scan_ranges:
            a, b = int(start_frame), int(end_frame)
            if a > b:
                continue
            check_points = {a, b}
            for mf in markers.keys():
                mi = int(mf)
                if a <= mi <= b:
                    check_points.add(mi)
            for f in sorted(check_points):
                if _vr180_at_frame(f):
                    return msg
            span = b - a + 1
            if span <= 4096:
                for f in range(a, b + 1):
                    if _vr180_at_frame(f):
                        return msg
        return None

    @staticmethod
    def _filter_scan_control(control: dict) -> dict:
        if not isinstance(control, dict):
            return {}
        return {k: v for k, v in control.items() if k in _ISSUE_SCAN_CONTROL_ALLOWLIST}

    @staticmethod
    def _filter_scan_face_params(
        params_by_face: dict, active_face_ids: list[str]
    ) -> dict:
        """Keep only ``SimilarityThresholdSlider`` for the listed face ids."""
        if not isinstance(params_by_face, dict):
            return {}
        out: dict = {}
        for fid in active_face_ids:
            pdata = params_by_face.get(fid)
            if isinstance(pdata, dict) and "SimilarityThresholdSlider" in pdata:
                out[fid] = {
                    "SimilarityThresholdSlider": pdata["SimilarityThresholdSlider"]
                }
        return out

    def _resolve_scan_state_for_frame(
        self,
        frame_number: int,
        base_control: ControlTypes,
        base_params: FacesParametersTypes,
        target_faces_snapshot: Optional[dict] = None,
        control_defaults_snapshot: Optional[ControlTypes] = None,
    ) -> tuple[ControlTypes, FacesParametersTypes]:
        """Resolve the effective control/parameter state for a scan frame.

        This mirrors playback/render marker semantics: if a marker exists at or
        before the frame, its parameter/control payload becomes the active state
        for that frame; otherwise the scan-start state remains active.
        """
        _dp = getattr(self.main_window, "default_parameters", None)
        default_data = getattr(_dp, "data", None) if _dp is not None else None
        if not isinstance(default_data, dict):
            default_data = {}

        def _active_face_ids() -> list[str]:
            if target_faces_snapshot is not None and isinstance(
                target_faces_snapshot, dict
            ):
                ids = [str(k) for k in target_faces_snapshot.keys()]
                if ids:
                    return ids
                if isinstance(base_params, dict) and base_params:
                    return [str(k) for k in base_params.keys()]
                return []
            live = getattr(self.main_window, "target_faces", {}) or {}
            ids = [str(k) for k in live.keys()]
            if ids:
                return ids
            if isinstance(base_params, dict) and base_params:
                return [str(k) for k in base_params.keys()]
            return []

        marker_data = video_control_actions._get_marker_data_for_position(  # type: ignore[attr-defined]
            self.main_window, frame_number
        )
        if not marker_data:
            ctrl = VideoProcessor._filter_scan_control(
                cast(dict, copy.deepcopy(base_control))
            )
            prm_raw = copy.deepcopy(base_params)
            active_ids = _active_face_ids()
            prm_out: dict = {}
            if isinstance(prm_raw, dict):
                for sid in active_ids:
                    pdata = prm_raw.get(sid)
                    if not isinstance(pdata, dict):
                        pdata = {}
                    th = pdata.get("SimilarityThresholdSlider")
                    if th is None:
                        th = default_data.get("SimilarityThresholdSlider", 50)
                    prm_out[sid] = {"SimilarityThresholdSlider": th}
            return cast(ControlTypes, ctrl), cast(FacesParametersTypes, prm_out)

        local_params_raw = copy.deepcopy(marker_data.get("parameters", {}))
        if isinstance(local_params_raw, dict):
            local_params: dict = {str(k): v for k, v in local_params_raw.items()}
        else:
            local_params = {}

        local_control: ControlTypes = cast(ControlTypes, {})
        local_control.update(
            cast(
                ControlTypes,
                copy.deepcopy(
                    control_defaults_snapshot
                    if control_defaults_snapshot is not None
                    else {}
                ),
            )
        )

        control_data = marker_data.get("control")
        if isinstance(control_data, dict):
            local_control.update(cast(ControlTypes, control_data).copy())

        local_control = cast(
            ControlTypes,
            VideoProcessor._filter_scan_control(cast(dict, local_control)),
        )

        active_ids = _active_face_ids()
        prm_out: dict = {}
        for sid in active_ids:
            pdata = local_params.get(sid)
            if not isinstance(pdata, dict):
                pdata = {}
            th = pdata.get("SimilarityThresholdSlider")
            if th is None:
                th = default_data.get("SimilarityThresholdSlider", 50)
            prm_out[sid] = {"SimilarityThresholdSlider": th}

        return local_control, cast(FacesParametersTypes, prm_out)

    def _build_issue_scan_state_segments(
        self,
        scan_ranges: List[Tuple[int, int]],
        base_control: ControlTypes,
        base_params: FacesParametersTypes,
        target_faces_snapshot: dict,
        control_defaults_snapshot: Optional[ControlTypes] = None,
    ) -> list[tuple[int, int, ControlTypes, FacesParametersTypes]]:
        """Group scan ranges into marker-stable segments."""
        marker_positions = sorted(
            int(frame_number)
            for frame_number in getattr(self.main_window, "markers", {}).keys()
        )
        segments: list[tuple[int, int, ControlTypes, FacesParametersTypes]] = []

        for start_frame, end_frame in scan_ranges:
            range_markers = [
                marker_frame
                for marker_frame in marker_positions
                if start_frame < marker_frame <= end_frame
            ]
            segment_start = start_frame
            local_control, local_params = self._resolve_scan_state_for_frame(
                start_frame,
                base_control,
                base_params,
                target_faces_snapshot,
                control_defaults_snapshot,
            )

            for next_marker_frame in range_markers + [end_frame + 1]:
                segment_end = next_marker_frame - 1
                if segment_end >= segment_start:
                    segments.append(
                        (segment_start, segment_end, local_control, local_params)
                    )
                if next_marker_frame <= end_frame:
                    segment_start = next_marker_frame
                    local_control, local_params = self._resolve_scan_state_for_frame(
                        next_marker_frame,
                        base_control,
                        base_params,
                        target_faces_snapshot,
                        control_defaults_snapshot,
                    )

        return segments

    def _reset_issue_scan_sequential_state(self) -> None:
        """Clear scan-local sequential detection state at tracking boundaries."""
        self.last_detected_faces = []
        self._smoothed_kps = {}
        self._smoothed_dense_kps = {}
        self._smoothed_dense_kps_203 = {}

    def _prepare_issue_scan_match_context(
        self,
        local_control: ControlTypes,
        local_params: FacesParametersTypes,
        target_faces_snapshot: IssueScanTargetSnapshot,
    ) -> dict[str, Any]:
        """Precompute target embeddings and thresholds for a stable scan segment."""
        recognition_model = str(
            local_control.get("RecognitionModelSelection", "arcface_128")
        )
        similarity_type = str(local_control.get("SimilarityTypeSelection", "Auto"))
        default_params = dict(self.main_window.default_parameters.data)
        prepared_targets: list[tuple[str, float, numpy.ndarray]] = []

        def _pick_scan_target_embedding(
            model_emb: dict[str, Any],
        ) -> Optional[numpy.ndarray]:
            if not isinstance(model_emb, dict):
                return None
            if (
                similarity_type in model_emb
                and isinstance(model_emb[similarity_type], numpy.ndarray)
                and model_emb[similarity_type].size > 0
            ):
                return cast(numpy.ndarray, model_emb[similarity_type])
            if similarity_type == "Auto":
                for key in ("Auto", "Opal", "Optimal", "Pearl"):
                    arr = model_emb.get(key)
                    if isinstance(arr, numpy.ndarray) and arr.size > 0:
                        return arr
                for arr in model_emb.values():
                    if isinstance(arr, numpy.ndarray) and arr.size > 0:
                        return cast(numpy.ndarray, arr)
            return None

        for target_id, target_face_snapshot in target_faces_snapshot.items():
            face_id_str = str(target_face_snapshot.get("face_id", target_id))
            face_specific_params = misc_helpers.copy_mapping_data(
                local_params.get(face_id_str)
            )
            params_pd = misc_helpers.ParametersDict(
                face_specific_params, default_params
            )
            target_embeddings = cast(
                IssueScanTargetEmbeddings,
                target_face_snapshot.get("embeddings_by_model", {}),
            )
            model_emb = target_embeddings.get(recognition_model, {})
            target_embedding = _pick_scan_target_embedding(
                cast(dict[str, Any], model_emb)
            )
            if (
                not isinstance(target_embedding, numpy.ndarray)
                or target_embedding.size == 0
            ):
                continue
            prepared_targets.append(
                (
                    face_id_str,
                    float(params_pd["SimilarityThresholdSlider"]),
                    target_embedding,
                )
            )

        return {
            "recognition_model": recognition_model,
            "similarity_type": similarity_type,
            "prepared_targets": prepared_targets,
        }

    def _find_best_target_match_for_scan(
        self,
        detected_embedding: numpy.ndarray,
        prepared_targets: list[tuple[str, float, numpy.ndarray]],
    ) -> str | None:
        """Return the best target face using a precomputed scan match context."""
        best_target = None
        highest_sim = -1.0

        for target_face_id, threshold, target_embedding in prepared_targets:
            sim = self.main_window.models_processor.findCosineDistance(
                detected_embedding, target_embedding
            )
            if sim >= threshold and sim > highest_sim:
                highest_sim = sim
                best_target = target_face_id

        return best_target

    def _build_issue_scan_target_embedding(
        self,
        target_face: Any,
        recognition_model: str,
        similarity_type: str,
    ) -> numpy.ndarray:
        cropped_face = getattr(target_face, "cropped_face", None)
        if not isinstance(cropped_face, numpy.ndarray) or cropped_face.size == 0:
            return numpy.array([])
        _mp_emb = self.main_window.models_processor
        if _mp_emb.device == "cuda" and torch.cuda.is_available():
            _mp_emb._sync_torch_cuda_device()
        image = numpy.ascontiguousarray(cropped_face)
        image_uint8 = (
            image if image.dtype == numpy.uint8 else image.astype("uint8", copy=False)
        )
        image_tensor = (
            torch.from_numpy(image_uint8)
            .to(_mp_emb.device, non_blocking=True)
            .permute(2, 0, 1)
        )
        height, width = image_uint8.shape[:2]
        full_face_kps = numpy.array(
            [
                [0.3 * width, 0.35 * height],
                [0.7 * width, 0.35 * height],
                [0.5 * width, 0.55 * height],
                [0.35 * width, 0.75 * height],
                [0.65 * width, 0.75 * height],
            ],
            dtype=numpy.float32,
        )
        face_emb, _ = self.main_window.models_processor.run_recognize_direct(
            image_tensor,
            full_face_kps,
            similarity_type,
            recognition_model,
        )
        return face_emb if isinstance(face_emb, numpy.ndarray) else numpy.array([])

    def prepare_issue_scan_target_faces_snapshot(
        self,
        scan_ranges: list[tuple[int, int]],
        base_control: ControlTypes,
        base_params: FacesParametersTypes,
        control_defaults_snapshot: Optional[ControlTypes] = None,
    ) -> IssueScanTargetSnapshot:
        """Build a worker-safe target-face snapshot for issue scans."""
        live_target_faces = dict(self.main_window.target_faces)
        if not live_target_faces:
            return {}

        scan_segments = self._build_issue_scan_state_segments(
            scan_ranges,
            base_control,
            base_params,
            live_target_faces,
            control_defaults_snapshot,
        )
        required_embedding_modes = {
            (
                str(local_control.get("RecognitionModelSelection", "arcface_128")),
                str(local_control.get("SimilarityTypeSelection", "Auto")),
            )
            for _start_frame, _end_frame, local_control, _local_params in scan_segments
        }
        if not required_embedding_modes:
            required_embedding_modes = {("arcface_128", "Auto")}

        target_faces_snapshot: IssueScanTargetSnapshot = {}
        for target_id, target_face in live_target_faces.items():
            embeddings_by_model: IssueScanTargetEmbeddings = {}
            for recognition_model, similarity_type in sorted(required_embedding_modes):
                model_embeddings = embeddings_by_model.setdefault(recognition_model, {})
                model_embeddings[similarity_type] = (
                    self._build_issue_scan_target_embedding(
                        target_face,
                        recognition_model,
                        similarity_type,
                    )
                )

            target_faces_snapshot[str(target_id)] = {
                "face_id": str(getattr(target_face, "face_id", target_id)),
                "embeddings_by_model": embeddings_by_model,
            }

        return target_faces_snapshot

    def scan_issue_frames(
        self,
        progress_callback=None,
        issue_found_callback=None,
        is_cancelled=None,
        scan_ranges: Optional[List[Tuple[int, int]]] = None,
        target_height: Optional[int] = None,
        base_control: Optional[dict] = None,
        base_params: Optional[dict] = None,
        target_faces_snapshot: Optional[IssueScanTargetSnapshot] = None,
        control_defaults_snapshot: Optional[dict] = None,
        reset_frame_number: Optional[int] = None,
    ) -> Optional[dict]:
        """Run a full-frame detection scan and return issue-frame results."""
        scan_ranges = scan_ranges or self._get_issue_scan_ranges()
        dropped_frames_snapshot = {
            int(frame) for frame in getattr(self.main_window, "dropped_frames", set())
        }
        total_frames = misc_helpers.count_issue_scan_frames(
            scan_ranges, dropped_frames_snapshot
        )
        if total_frames <= 0:
            if reset_frame_number is not None:
                self.current_frame_number = int(reset_frame_number)
            return {
                "issue_frames_by_face": {},
                "frames_scanned": 0,
                "faces_with_issues": 0,
                "cancelled": False,
            }

        live_ctrl = dict(getattr(self.main_window, "control", {}) or {})
        unavailable = VideoProcessor.get_issue_scan_unavailable_reason(
            live_ctrl,
            scan_ranges,
            getattr(self.main_window, "markers", None) or {},
            fallback_control=live_ctrl,
        )
        if unavailable:
            raise RuntimeError(unavailable)

        scan_target_height_arg = target_height
        target_height = (
            target_height
            if target_height is not None
            else self._get_target_input_height()
        )

        capture = misc_helpers.open_video_capture(self.media_path, self.main_window)
        if not capture or not capture.isOpened():
            raise RuntimeError("Could not open the selected video for scanning.")
        base_control = cast(
            ControlTypes,
            copy.deepcopy(
                base_control if base_control is not None else self.main_window.control
            ),
        )
        base_params = cast(
            FacesParametersTypes,
            copy.deepcopy(
                base_params if base_params is not None else self.main_window.parameters
            ),
        )
        if target_faces_snapshot is None:
            target_faces_snapshot = self.prepare_issue_scan_target_faces_snapshot(
                scan_ranges,
                base_control,
                base_params,
                cast(Optional[ControlTypes], control_defaults_snapshot),
            )
        else:
            target_faces_snapshot = cast(
                IssueScanTargetSnapshot,
                dict(target_faces_snapshot),
            )
        previous_last_detected_faces = copy.deepcopy(
            getattr(self, "last_detected_faces", [])
        )
        previous_smoothed_kps = copy.deepcopy(getattr(self, "_smoothed_kps", {}))
        previous_smoothed_dense_kps = copy.deepcopy(
            getattr(self, "_smoothed_dense_kps", {})
        )
        previous_smoothed_dense_kps_203 = copy.deepcopy(
            getattr(self, "_smoothed_dense_kps_203", {})
        )
        total_frames_scanned = 0
        tracking_enabled = False
        issue_frames_by_face: dict[str, set[int]] = {
            str(face_id): set() for face_id in target_faces_snapshot.keys()
        }

        try:
            self._reset_issue_scan_sequential_state()
            scan_segments = self._build_issue_scan_state_segments(
                scan_ranges,
                base_control,
                base_params,
                target_faces_snapshot,
                cast(Optional[ControlTypes], control_defaults_snapshot),
            )
            tracking_enabled = any(
                bool(local_control.get("FaceTrackingEnableToggle", False))
                for _start_frame, _end_frame, local_control, _local_params in scan_segments
            )
            if tracking_enabled:
                self.main_window.models_processor.face_detectors.reset_tracker()
            previous_segment_tracking_enabled: Optional[bool] = None
            previous_bytetrack_sig: Optional[tuple[Any, ...]] = None

            def emit_progress(frame_number: int) -> None:
                if progress_callback:
                    progress_callback(total_frames_scanned, total_frames, frame_number)

            def emit_issue(face_id: str, frame_number: int) -> None:
                normalized_face_id = str(face_id)
                face_frames = issue_frames_by_face.setdefault(normalized_face_id, set())
                normalized_frame = int(frame_number)
                if normalized_frame in face_frames:
                    return
                face_frames.add(normalized_frame)
                if issue_found_callback:
                    issue_found_callback(normalized_face_id, normalized_frame)

            def build_result(cancelled: bool) -> dict[str, Any]:
                faces_with_issues = sum(
                    1 for frames in issue_frames_by_face.values() if frames
                )
                return {
                    "issue_frames_by_face": {
                        face_id: sorted(frames)
                        for face_id, frames in issue_frames_by_face.items()
                    },
                    "frames_scanned": total_frames_scanned,
                    "faces_with_issues": faces_with_issues,
                    "cancelled": cancelled,
                }

            for start_frame, end_frame, local_control, local_params in scan_segments:
                current_segment_tracking_enabled = bool(
                    local_control.get("FaceTrackingEnableToggle", False)
                )
                bt_sig: Optional[tuple[Any, ...]] = None
                if current_segment_tracking_enabled:
                    bt_sig = (
                        local_control.get("ByteTrackTrackThreshSlider"),
                        local_control.get("ByteTrackMatchThreshSlider"),
                        local_control.get("ByteTrackTrackBufferSlider"),
                    )
                if (
                    current_segment_tracking_enabled
                    and previous_segment_tracking_enabled is False
                ):
                    self.main_window.models_processor.face_detectors.reset_tracker()
                    self._reset_issue_scan_sequential_state()
                elif (
                    current_segment_tracking_enabled
                    and previous_bytetrack_sig is not None
                    and bt_sig is not None
                    and bt_sig != previous_bytetrack_sig
                ):
                    self.main_window.models_processor.face_detectors.reset_tracker()
                    self._reset_issue_scan_sequential_state()
                match_context = self._prepare_issue_scan_match_context(
                    local_control, local_params, target_faces_snapshot
                )
                misc_helpers.seek_frame(capture, start_frame)
                self.current_frame_number = start_frame
                frame_number = start_frame

                while frame_number <= end_frame:
                    if is_cancelled and is_cancelled():
                        return build_result(True)
                    if frame_number in dropped_frames_snapshot:
                        next_frame = frame_number + 1
                        while (
                            next_frame <= end_frame
                            and next_frame in dropped_frames_snapshot
                        ):
                            next_frame += 1
                        self.current_frame_number = next_frame
                        misc_helpers.seek_frame(capture, self.current_frame_number)
                        frame_number = next_frame
                        continue

                    seg_preview_h = (
                        VideoProcessor._preview_target_height_from_scan_control(
                            cast(dict, local_control)
                        )
                    )
                    preview_for_read = (
                        seg_preview_h
                        if seg_preview_h is not None
                        else scan_target_height_arg
                    )
                    ret, frame_bgr = misc_helpers.read_frame(
                        capture,
                        self.media_rotation,
                        preview_target_height=preview_for_read,
                    )
                    if not ret or not isinstance(frame_bgr, numpy.ndarray):
                        for face_id in issue_frames_by_face:
                            emit_issue(face_id, frame_number)
                        self.current_frame_number = frame_number + 1
                        misc_helpers.seek_frame(capture, self.current_frame_number)
                        total_frames_scanned += 1
                        emit_progress(frame_number)
                        frame_number += 1
                        continue

                    frame_rgb = misc_helpers.bgr_uint8_to_rgb_contiguous(frame_bgr)
                    frame_rgb_uint8 = (
                        frame_rgb
                        if frame_rgb.dtype == numpy.uint8
                        else frame_rgb.astype("uint8", copy=False)
                    )
                    _mp_u = self.main_window.models_processor
                    _dev_u = (
                        _mp_u.get_effective_torch_device()
                        if _mp_u.device == "cuda"
                        else _mp_u.device
                    )
                    frame_tensor = misc_helpers.rgb_hwc_uint8_numpy_to_torch_chw(
                        frame_rgb_uint8,
                        _dev_u,
                    )
                    self.current_frame_number = frame_number
                    bboxes, kpss_5, _, _, _, _ = self._run_sequential_detection(
                        frame_rgb,
                        local_control,
                        local_params,
                        frame_tensor=frame_tensor,
                        frame_number=frame_number,
                        force_detection=True,
                        detector_control_override=dict(local_control),
                    )
                    detected_embeddings: list[numpy.ndarray] = []
                    if (
                        isinstance(bboxes, numpy.ndarray)
                        and bboxes.shape[0] > 0
                        and isinstance(kpss_5, numpy.ndarray)
                        and kpss_5.shape[0] > 0
                    ):
                        max_faces = min(bboxes.shape[0], kpss_5.shape[0])
                        recognition_model = match_context["recognition_model"]
                        similarity_type = match_context["similarity_type"]
                        for face_index in range(max_faces):
                            face_kps = kpss_5[face_index]
                            face_bbox = bboxes[face_index]
                            if not misc_helpers.is_detected_face_eligible_for_matching(
                                face_kps,
                                face_bbox,
                                FrameWorker._MIN_FACE_PIXELS,
                            ):
                                continue
                            face_emb, _ = (
                                self.main_window.models_processor.run_recognize_direct(
                                    frame_tensor,
                                    face_kps,
                                    similarity_type,
                                    recognition_model,
                                )
                            )
                            if (
                                isinstance(face_emb, numpy.ndarray)
                                and face_emb.size > 0
                            ):
                                detected_embeddings.append(face_emb)
                    del frame_tensor

                    matched_face_ids: set[str] = set()
                    prepared_targets = match_context["prepared_targets"]
                    for detected_embedding in detected_embeddings:
                        best_target_face_id = self._find_best_target_match_for_scan(
                            detected_embedding, prepared_targets
                        )
                        if best_target_face_id is not None:
                            matched_face_ids.add(best_target_face_id)

                    for face_id in issue_frames_by_face:
                        if face_id not in matched_face_ids:
                            emit_issue(face_id, frame_number)
                    total_frames_scanned += 1
                    emit_progress(frame_number)
                    frame_number += 1
                previous_segment_tracking_enabled = current_segment_tracking_enabled
                if bt_sig is not None:
                    previous_bytetrack_sig = bt_sig

            return build_result(False)
        finally:
            self.last_detected_faces = previous_last_detected_faces
            self._smoothed_kps = previous_smoothed_kps
            self._smoothed_dense_kps = previous_smoothed_dense_kps
            self._smoothed_dense_kps_203 = previous_smoothed_dense_kps_203
            if tracking_enabled:
                self.main_window.models_processor.face_detectors.reset_tracker()
            self.current_frame_number = (
                reset_frame_number
                if reset_frame_number is not None
                else int(self.main_window.videoSeekSlider.value())
            )
            misc_helpers.release_capture(capture)

    def _extract_audio_segments(
        self,
        segments: List[Tuple[int, int]],
        temp_audio_dir: str,
        frame_origin: int = 0,
        time_offset_sec: float = 0.0,
    ) -> Tuple[bool, List[str]]:
        """
        Extract audio from the original media for each frame segment.

        Returns: (success: bool, audio_files: List[str])
            - success: True if all segments extracted successfully
            - audio_files: List of paths to extracted audio files
        """
        audio_files = []
        src_fps = float(getattr(self, "recording_source_fps", 0.0) or self.fps or 0.0)

        for idx, (start_frame, end_frame) in enumerate(segments):
            if src_fps > 0:
                start_time = time_offset_sec + max(
                    0.0, (start_frame - frame_origin) / src_fps
                )
                end_time = time_offset_sec + max(
                    0.0, ((end_frame + 1) - frame_origin) / src_fps
                )
            else:
                start_time = time_offset_sec
                end_time = time_offset_sec

            # Skip empty segments (should not happen with our segment identification, but safety check)
            if start_time >= end_time:
                print(
                    f"[WARN] Skipping empty audio segment {idx + 1} (start_time={start_time:.3f}s >= end_time={end_time:.3f}s)"
                )
                continue

            # Use a containerized AAC output rather than raw ADTS .aac.
            # Raw AAC concatenation is brittle on some skipped-frame rebuilds,
            # especially for MKV-derived inputs with awkward timestamps.
            audio_file = os.path.join(temp_audio_dir, f"audio_segment_{idx:04d}.m4a")
            audio_files.append(audio_file)

            # Pad with silence so ranges past the end of a short audio track still
            # produce a valid file. FFmpeg trims to -ss/-to after the filters, so the
            # padding is measured from the start of the media.
            audio_filter = (
                f"aresample=async=1:first_pts=0,apad=whole_dur={end_time:.6f}"
            )

            # Always normalize skipped-frame rebuild audio to AAC-in-M4A.
            # This keeps the concat/remux path codec-agnostic for any source
            # audio format that FFmpeg can decode from the input media.
            media_path: str = self.media_path  # type: ignore[assignment]
            args: list[str] = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "warning",
                "-err_detect",
                "ignore_err",
                "-i",
                media_path,
                "-ss",
                str(start_time),
                "-to",
                str(end_time),
                "-vn",
                "-map",
                "0:a:0?",
                "-af",
                audio_filter,
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-y",
                audio_file,
            ]

            try:
                print(
                    f"[INFO] Extracting audio segment {idx + 1}/{len(segments)}: {start_time:.3f}s → {end_time:.3f}s"
                )
                subprocess.run(args, check=True, capture_output=True, text=True)

                # Validate output; if it's not valid, retry once with the same
                # normalized extraction settings to rule out a transient failure.
                if not self._validate_audio_file(audio_file):
                    print(
                        f"[WARN] Validation failed for segment {idx + 1}, retrying extraction once"
                    )
                    re_args: list[str] = [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "warning",
                        "-err_detect",
                        "ignore_err",
                        "-i",
                        media_path,
                        "-ss",
                        str(start_time),
                        "-to",
                        str(end_time),
                        "-vn",
                        "-map",
                        "0:a:0?",
                        "-af",
                        audio_filter,
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                        "-y",
                        audio_file,
                    ]
                    try:
                        subprocess.run(
                            re_args, check=True, capture_output=True, text=True
                        )
                    except subprocess.CalledProcessError as e2:
                        print(
                            f"[ERROR] Retry extraction failed for segment {idx + 1}: {e2}"
                        )
                        print(f"[ERROR] FFmpeg stderr: {e2.stderr}")
                        for audio in audio_files:
                            try:
                                os.remove(audio)
                            except OSError:
                                pass
                        return False, []
                    if not self._validate_audio_file(audio_file):
                        print(
                            f"[ERROR] Retried segment {idx + 1} is still invalid after validation"
                        )
                        for audio in audio_files:
                            try:
                                os.remove(audio)
                            except OSError:
                                pass
                        return False, []

                print(f"[INFO] Segment {idx + 1} extracted successfully")
            except subprocess.CalledProcessError as e:
                print(f"[ERROR] Failed to extract audio segment {idx + 1}: {e}")
                print(f"[ERROR] FFmpeg stderr: {e.stderr}")
                print(f"[ERROR] FFmpeg command: {' '.join(args)}")
                # Cleanup partial files
                for audio in audio_files:
                    try:
                        os.remove(audio)
                    except OSError:
                        pass
                return False, []
            except FileNotFoundError:
                print("[ERROR] FFmpeg not found. Cannot extract audio segments.")
                return False, []

        print(f"[INFO] All {len(segments)} audio segment(s) extracted successfully")
        return True, audio_files

    def _validate_audio_file(self, audio_file_path: str) -> bool:
        """
        Validate that an audio file can be properly decoded by FFmpeg.
        Returns True if audio is valid, False if corrupted.
        """
        if not os.path.exists(audio_file_path):
            print(f"[ERROR] Audio file does not exist: {audio_file_path}")
            return False

        try:
            # Try to probe the audio file with ffprobe
            args = [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                audio_file_path,
            ]
            result = subprocess.run(args, capture_output=True, text=True, timeout=30)

            if result.returncode != 0:
                print(f"[WARN] ffprobe failed for {audio_file_path}: {result.stderr}")
                return False

            # Check if we got valid JSON output
            import json

            probe_data = json.loads(result.stdout)

            # Check if there's an audio stream
            audio_streams = [
                s
                for s in probe_data.get("streams", [])
                if s.get("codec_type") == "audio"
            ]
            if not audio_streams:
                print(f"[WARN] No audio stream found in {audio_file_path}")
                return False

            # Check duration
            format_info = probe_data.get("format", {})
            duration = format_info.get("duration")
            if duration is None or float(duration) <= 0:
                print(f"[WARN] Invalid or zero duration in {audio_file_path}")
                return False

            print(f"[INFO] Audio validation passed: {duration}s duration")
            return True

        except subprocess.TimeoutExpired:
            print(f"[WARN] Audio validation timed out for {audio_file_path}")
            return False
        except json.JSONDecodeError:
            print(f"[WARN] Invalid ffprobe output for {audio_file_path}")
            return False
        except Exception as e:
            print(f"[WARN] Audio validation failed for {audio_file_path}: {e}")
            return False

    @staticmethod
    def _parse_ffprobe_frame_rate_fraction(rate_str: str) -> float | None:
        if not rate_str or rate_str == "0/0":
            return None
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            try:
                d = float(den)
                if d == 0:
                    return None
                return float(num) / d
            except ValueError:
                return None
        try:
            return float(rate_str)
        except ValueError:
            return None

    def _video_file_has_audio_stream(self, file_path: str) -> bool:
        """True if ffprobe finds at least one audio stream (for safe -map in post-process)."""
        if not file_path or not os.path.isfile(file_path):
            return False
        try:
            args = [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
                file_path,
            ]
            result = subprocess.run(
                args, capture_output=True, text=True, timeout=60, check=False
            )
            return result.returncode == 0 and bool(result.stdout.strip())
        except Exception:
            return False

    def _probe_video_stream_fps(self, file_path: str) -> float | None:
        """Return container-reported video FPS via ffprobe (avg_frame_rate, then r_frame_rate)."""
        if not file_path or not os.path.isfile(file_path):
            return None
        try:
            args = [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=avg_frame_rate,r_frame_rate",
                "-of",
                "json",
                file_path,
            ]
            result = subprocess.run(
                args, capture_output=True, text=True, timeout=120, check=False
            )
            if result.returncode != 0:
                return None
            data = json.loads(result.stdout)
            streams = data.get("streams") or []
            if not streams:
                return None
            st0 = streams[0]
            for key in ("avg_frame_rate", "r_frame_rate"):
                fps = self._parse_ffprobe_frame_rate_fraction(str(st0.get(key) or ""))
                if fps is not None and fps > 1.0:
                    return fps
            return None
        except Exception as e:
            print(f"[WARN] Failed to probe video FPS for {file_path}: {e}")
            return None

    def _run_post_record_passes(self, final_file_path: str) -> None:
        """Optional passes over the saved video: upscaling, then frame generation.

        One after the other: both replace the file, and frame generation reads
        its size when it starts.
        """
        # A copy: the next job may load other settings before the upscaling ends.
        ctrl = dict(self.main_window.control)
        try:
            if self._start_post_record_upscale(final_file_path, ctrl):
                return
        except Exception as e:
            # Callers would take an exception for a failed save and write it again.
            print(f"[ERROR] Post-record upscaling could not start: {e}")
        self._apply_post_record_minterpolate_if_enabled(final_file_path, ctrl)

    def _start_post_record_upscale(
        self, final_file_path: str, ctrl: Dict[str, Any]
    ) -> bool:
        """Upscale the saved video with FlashVSR+ Turbo on a background thread.

        Returns False when there is nothing to do. Otherwise
        ``post_record_upscale_done`` is emitted at the end, also on failure. The
        saved video is only replaced once the upscaled file is complete.
        """
        from app.helpers import rife_framegen
        from app.processors.pytorch_extras.pipeline_upscaler.flashvsr_turbo import (
            FlashVSRTurbo,
            working_size,
        )
        from app.processors.pytorch_extras.pipeline_upscaler.scale import (
            pipeline_upscaler_is_post_record,
            pipeline_upscaler_scale_factor,
        )

        if not pipeline_upscaler_is_post_record(ctrl):
            return False
        if not final_file_path or not os.path.isfile(final_file_path):
            return False
        if ctrl.get("HDREncodeToggle", False):
            print(
                "[WARN] FlashVSR+ Turbo skipped: it re-encodes in SDR and would lose "
                "the HDR master."
            )
            return False
        fps = self._probe_video_stream_fps(final_file_path)
        metrics = self._probe_source_video_metrics(final_file_path)
        if not fps or not metrics:
            print("[WARN] FlashVSR+ Turbo skipped: could not probe the video.")
            return False
        width, height = int(metrics["width"]), int(metrics["height"])
        scale = pipeline_upscaler_scale_factor(ctrl)
        out_w, out_h = (width * scale) & ~1, (height * scale) & ~1
        has_audio = self._video_file_has_audio_stream(final_file_path)
        encoder_args = self._rife_framegen_encoder_args(ctrl)
        color_fix = bool(ctrl.get("PipelineUpscalerColorFixToggle", True))

        def _run() -> tuple[str, str]:
            """Returns (path of the upscaled video, message)."""
            src = Path(final_file_path)
            tmp_path = str(
                src.parent / f"{src.stem}_upscaled_{uuid.uuid4().hex[:8]}.mp4"
            )
            mp = self.main_window.models_processor
            turbo = FlashVSRTurbo(gpu_lock=mp.cuda_graph_capture_lock)
            t0 = time.perf_counter()
            try:
                turbo.ensure_ready()
                free = turbo.free_vram_gib()
                size = working_size(out_h, out_w, free)
                if size is None:
                    raise RuntimeError(
                        f"not enough free VRAM ({free:.1f} GB); unload other models"
                    )
                resized = size != (out_h, out_w)
                print(
                    f"[INFO] FlashVSR+ Turbo: {width}x{height} -> {out_w}x{out_h}"
                    + (
                        f", computed at {size[1]}x{size[0]} to fit in the "
                        f"{free:.1f} GB of free VRAM"
                        if resized
                        else ""
                    )
                )
                turbo.load(size, color_fix=color_fix)
                total = int((self._probe_video_duration(final_file_path) or 0) * fps)
                next_report = [0.0]

                def _progress(n: int) -> None:
                    if total and n / total >= next_report[0]:
                        print(
                            f"[INFO] FlashVSR+ Turbo: {min(100, 100 * n // total)}% "
                            f"({n}/{total} frames, {time.perf_counter() - t0:.0f}s)"
                        )
                        next_report[0] += 0.1

                def _process(frames, write) -> None:
                    def _write(frame: numpy.ndarray) -> None:
                        if resized:
                            frame = cv2.resize(
                                frame,
                                (out_w, out_h),
                                interpolation=cv2.INTER_LANCZOS4,
                            )
                        write(frame)

                    turbo.upscale(frames, size, _write)

                written = rife_framegen.stream_through_ffmpeg(
                    final_file_path,
                    tmp_path,
                    width=width,
                    height=height,
                    out_width=out_w,
                    out_height=out_h,
                    fps_in=fps,
                    fps_out=fps,
                    process=_process,
                    video_encoder_args=[*encoder_args, *key_frame_args(ctrl, fps)],
                    has_audio=has_audio,
                    progress=_progress,
                )
            except BaseException:
                if os.path.isfile(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
                raise
            finally:
                turbo.unload()
            detail = f"{written} frames, {time.perf_counter() - t0:.0f}s" + (
                f", computed at {size[1]}x{size[0]} for lack of VRAM" if resized else ""
            )
            try:
                os.replace(tmp_path, final_file_path)
            except OSError as e:
                # Most likely open in a player: keep the work under its own name.
                print(f"[WARN] FlashVSR+ Turbo could not replace the video: {e}")
                return tmp_path, (
                    f"The original is in use; upscaled to {out_w}x{out_h} ({detail}) "
                    f"as: {tmp_path}"
                )
            return final_file_path, (
                f"Upscaled to {out_w}x{out_h} ({detail}): {final_file_path}"
            )

        def _worker() -> None:
            try:
                with rife_framegen.EXPORT_LOCK:
                    path, msg = _run()
                print(f"[INFO] FlashVSR+ Turbo finished. {msg}")
                self.post_record_upscale_done.emit(True, msg, path, ctrl)
            except Exception as e:
                print(f"[ERROR] FlashVSR+ Turbo failed; original kept: {e}")
                self.post_record_upscale_done.emit(
                    False,
                    f"Upscaling failed; the original video was kept. {e}",
                    final_file_path,
                    ctrl,
                )

        common_widget_actions.create_and_show_toast_message(
            self.main_window,
            "Upscaling in Background",
            "FlashVSR+ Turbo is upscaling the saved video. It is replaced when done; "
            "keep the app open.",
        )
        threading.Thread(
            target=_worker, name="FlashVSRTurboPostRecord", daemon=True
        ).start()
        return True

    @Slot(bool, str, str, object)
    def _on_post_record_upscale_done(
        self, success: bool, message: str, video_path: str, ctrl: Any
    ) -> None:
        common_widget_actions.create_and_show_toast_message(
            self.main_window,
            "Upscaling Done" if success else "Upscaling Failed",
            message,
            style_type="success" if success else "warning",
        )
        self._apply_post_record_minterpolate_if_enabled(video_path, ctrl)

    def _apply_post_record_minterpolate_if_enabled(
        self, final_file_path: str, ctrl: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Optional second FFmpeg pass: motion-compensated frame interpolation (minterpolate).

        Runs only when PostRecordFrameGenEnableToggle is on. Re-encodes video with libx264;
        audio is stream-copied (duration unchanged). For HDR or 10-bit masters, quality may
        differ; disable if unacceptable.

        Future inline neural interpolation (RIFE/ONNX) would need: output FPS = source_fps * mult;
        metronome and raw FFmpeg -r aligned; audio via atempo or remux after offline pass;
        frame indices remapped for markers; workers must supply ordered pairs (N, N+1) before
        emitting synthetic frames.
        """
        if ctrl is None:
            ctrl = self.main_window.control
        if not ctrl.get("PostRecordFrameGenEnableToggle", False):
            return
        if not final_file_path or not os.path.isfile(final_file_path):
            return
        if os.path.getsize(final_file_path) <= 0:
            return

        mult_raw = ctrl.get("PostRecordFrameGenFPSMultSelection", "2")
        try:
            mult = int(str(mult_raw))
        except (TypeError, ValueError):
            mult = 2
        mult = max(2, min(mult, 4))

        fps_in = self._probe_video_stream_fps(final_file_path)
        if fps_in is None or fps_in <= 0:
            print(
                "[WARN] Post-record frame generation: could not probe FPS; skipping minterpolate."
            )
            return

        method = str(
            ctrl.get("PostRecordFrameGenMethodSelection", "FFmpeg minterpolate")
        )
        if method.startswith("RIFE"):
            self._start_rife_post_record_framegen(
                final_file_path, fps_in, mult, ctrl=ctrl
            )
            return
        if method == NVIDIA_FRAMEGEN_METHOD:
            self._start_rife_post_record_framegen(
                final_file_path, fps_in, mult, engine="NVIDIA", ctrl=ctrl
            )
            return

        fps_out = min(fps_in * float(mult), 120.0)
        if fps_out <= fps_in + 1e-3:
            return

        has_audio = self._video_file_has_audio_stream(final_file_path)

        src = Path(final_file_path)
        tmp_path = str(src.parent / f"{src.stem}_minterp_{uuid.uuid4().hex[:8]}.mp4")
        vf = (
            f"minterpolate=fps={fps_out:.6f}:mi_mode=mci:"
            f"mc_mode=aobmc:me_mode=bidir:vsbmc=1"
        )
        args = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            final_file_path,
            "-vf",
            vf,
            "-map",
            "0:v:0",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            *key_frame_args(ctrl, fps_out),
        ]
        if has_audio:
            args.extend(["-map", "0:a:0", "-c:a", "copy"])
        args.append(tmp_path)
        try:
            print(
                f"[INFO] Post-record frame generation: {fps_in:.4f} -> {fps_out:.4f} fps "
                f"({mult}x) via FFmpeg minterpolate..."
            )
            subprocess.run(args, check=True, timeout=7200)
            os.replace(tmp_path, final_file_path)
            print("[INFO] Post-record frame generation finished successfully.")
        except FileNotFoundError:
            print("[ERROR] FFmpeg not found; post-record frame generation skipped.")
            if os.path.isfile(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        except subprocess.TimeoutExpired:
            print("[ERROR] Post-record minterpolate timed out.")
            if os.path.isfile(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] Post-record minterpolate failed: {e}")
            if os.path.isfile(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        except OSError as e:
            print(f"[ERROR] Could not replace output after minterpolate: {e}")
            if os.path.isfile(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def _rife_framegen_encoder_args(
        self, ctrl: Optional[Dict[str, Any]] = None
    ) -> list[str]:
        """SDR encoder settings of the recording (hevc_nvenc, quality slider)."""
        if ctrl is None:
            ctrl = self.main_window.control
        return [
            "-vf",
            "scale=in_range=pc:out_range=tv:out_color_matrix=bt709"
            ",setparams=color_primaries=bt709:color_trc=bt709",
            "-c:v",
            "hevc_nvenc",
            "-preset",
            str(ctrl.get("FFPresetsSDRSelection", "p5")),
            "-profile:v",
            "main10",
            "-cq",
            str(int(ctrl.get("FFQualitySlider", 20))),
            "-pix_fmt",
            "yuv420p10le",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-tag:v",
            "hvc1",
        ]

    def _start_rife_post_record_framegen(
        self,
        final_file_path: str,
        fps_in: float,
        mult: int,
        engine: str = "RIFE",
        ctrl: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Neural frame generation (RIFE or NVIDIA) after recording, on a background thread:
        minutes of GPU work must not freeze the window. The saved video is only
        replaced once the interpolated file is complete.
        """
        from app.helpers import rife_framegen

        if ctrl is None:
            ctrl = self.main_window.control
        if ctrl.get("HDREncodeToggle", False):
            print(
                f"[WARN] Post-record {engine} frame generation skipped: it re-encodes in SDR "
                "and would lose the HDR master."
            )
            return
        mult = rife_framegen.capped_multiplier(mult, fps_in)
        if mult < 2:
            print(
                f"[INFO] Post-record {engine} frame generation skipped: {fps_in:.2f} fps "
                f"has no multiple of at least 2 up to {rife_framegen.MAX_OUTPUT_FPS:.0f} fps."
            )
            return
        metrics = self._probe_source_video_metrics(final_file_path)
        if not metrics:
            print(
                f"[WARN] Post-record {engine} frame generation: could not probe the video."
            )
            return
        width, height = int(metrics["width"]), int(metrics["height"])
        has_audio = self._video_file_has_audio_stream(final_file_path)
        encoder_args = self._rife_framegen_encoder_args(ctrl)
        model_key = "RifePreviewInterp"

        def _worker() -> None:
            with rife_framegen.EXPORT_LOCK:
                _run()

        def _run() -> None:
            src = Path(final_file_path)
            tmp_path = str(
                src.parent / f"{src.stem}_framegen_{uuid.uuid4().hex[:8]}.mp4"
            )
            nvidia = None
            try:
                mp = self.main_window.models_processor
                fe = mp.frame_enhancers
                if engine == "NVIDIA":
                    nvidia = fe.make_nvidia_framegen(high_quality=True)
                elif not mp.get_onnx_session(model_key) and not mp.load_model(
                    model_key
                ):
                    # The interpolator would fall back to a 50% blend: worse than nothing.
                    raise RuntimeError(f"RIFE model {model_key} could not be loaded")
                total = int(self._probe_video_duration(final_file_path) or 0)
                total_out = int(total * fps_in) * mult if total else 0
                next_report = [0.0]
                t0 = time.perf_counter()

                def _progress(n: int) -> None:
                    if total_out and n / total_out >= next_report[0]:
                        print(
                            f"[INFO] {engine} frame generation: {min(100, 100 * n // total_out)}% "
                            f"({n}/{total_out} frames, {time.perf_counter() - t0:.0f}s)"
                        )
                        next_report[0] += 0.1

                print(
                    f"[INFO] Post-record frame generation: {fps_in:.4f} -> "
                    f"{fps_in * mult:.4f} fps ({mult}x) via {engine}..."
                )
                written = rife_framegen.run_rife_framegen(
                    final_file_path,
                    tmp_path,
                    width=width,
                    height=height,
                    fps_in=fps_in,
                    mult=mult,
                    interpolate=nvidia.interpolate
                    if nvidia is not None
                    else lambda a, b, t: fe.run_rife_preview_interpolate(
                        a, b, t, model_key=model_key, strict=True
                    ),
                    video_encoder_args=[
                        *encoder_args,
                        *key_frame_args(ctrl, fps_in * mult),
                    ],
                    has_audio=has_audio,
                    progress=_progress,
                )
                os.replace(tmp_path, final_file_path)
                msg = (
                    f"Smoothed to {fps_in * mult:.0f} fps ({written} frames, "
                    f"{time.perf_counter() - t0:.0f}s): {final_file_path}"
                )
                print(f"[INFO] {engine} frame generation finished. {msg}")
                self.post_record_framegen_done.emit(True, msg)
            except Exception as e:
                print(f"[ERROR] {engine} frame generation failed; original kept: {e}")
                if os.path.isfile(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
                self.post_record_framegen_done.emit(
                    False, f"Frame generation failed; the original video was kept. {e}"
                )
            finally:
                if nvidia is not None:
                    nvidia.close()

        threading.Thread(
            target=_worker, name="RifePostRecordFrameGen", daemon=True
        ).start()

    @Slot(bool, str)
    def _on_post_record_framegen_done(self, success: bool, message: str) -> None:
        common_widget_actions.create_and_show_toast_message(
            self.main_window,
            "Frame Generation Done" if success else "Frame Generation Failed",
            message,
            style_type="success" if success else "warning",
        )

    def _probe_video_duration(self, file_path: str) -> float | None:
        """
        Return the duration (in seconds) of the video file at `file_path` using
        ffprobe.  If probing fails for any reason the function returns None.
        """
        if not file_path or not os.path.isfile(file_path):
            return None
        try:
            args = [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                file_path,
            ]
            result = subprocess.run(args, capture_output=True, text=True, timeout=30)
            if result.returncode != 0:
                return None
            duration_str = result.stdout.strip()
            return float(duration_str) if duration_str else None
        except Exception as e:
            print(f"[WARN] Failed to probe video duration for {file_path}: {e}")
            return None

    def _compute_play_end(self) -> Tuple[float, int, int, float | None]:
        """Compute timing values used when finalizing a recording.

        Returns a tuple of:
          (play_end_time, end_frame_for_calc, frames_actually_processed, duration_probed)

        ``duration_probed`` is the length of the temp video file if probing
        succeeded, otherwise ``None``.  ``play_end_time`` is always an absolute
        timestamp in the original media timeline (i.e. includes ``play_start_time``).
        """
        end_frame = min(self.next_frame_to_display, self.max_frame_number + 1)
        frames_processed = end_frame - self.total_skipped_frames

        duration = None
        if self.temp_file and Path(self.temp_file).is_file():
            duration = self._probe_video_duration(self.temp_file)

        if duration is not None:
            play_end = self.play_start_time + duration
        elif self.frames_written > 0 and self.fps > 0:
            play_end = self.play_start_time + (self.frames_written / float(self.fps))
        else:
            play_end = float(end_frame / float(self.fps)) if self.fps > 0 else 0.0

        return play_end, end_frame, frames_processed, duration

    def _concatenate_audio_segments(
        self, audio_files: List[str], temp_audio_dir: str
    ) -> Optional[str]:
        """
        Concatenate multiple audio files into a single audio file using FFmpeg concat demuxer.

        Returns: Path to concatenated audio file, or None if failed
        """

        if not audio_files:
            print("[ERROR] No audio segments to concatenate")
            return None

        if len(audio_files) == 1:
            # Only one segment, return it directly
            print("[INFO] Only one audio segment, no concatenation needed")
            return audio_files[0]

        # Create concat manifest file
        concat_file = os.path.join(temp_audio_dir, "concat_manifest.txt")
        try:
            # FFmpeg reads the manifest as UTF-8 whatever the Windows code page is.
            with open(concat_file, "w", encoding="utf-8") as f:
                for audio_file in audio_files:
                    # FFmpeg concat demuxer expects absolute paths
                    abs_path = os.path.abspath(audio_file)
                    formatted_path = abs_path.replace("\\", "/")
                    f.write(f"file '{formatted_path}'\n")
            print(f"[INFO] Created concat manifest with {len(audio_files)} segments")
        except OSError as e:
            print(f"[ERROR] Failed to create concat manifest: {e}")
            return None

        output_audio = os.path.join(temp_audio_dir, "audio_concatenated.m4a")

        # FFmpeg concat demuxer command
        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",  # Allow absolute filenames
            "-i",
            concat_file,
            "-vn",
            # Re-encode once here to flatten the segment timestamps into a
            # single monotonic audio stream before the final mux.
            "-af",
            "aresample=async=1:first_pts=0",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-y",
            output_audio,
        ]

        try:
            print(f"[INFO] Concatenating {len(audio_files)} audio segment(s)...")
            subprocess.run(args, check=True)
            print("[INFO] ✓ Successfully concatenated audio segments")
            return output_audio
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] Failed to concatenate audio segments: {e}")
            print(f"[ERROR] FFmpeg command: {' '.join(args)}")
            return None
        except FileNotFoundError:
            print("[ERROR] FFmpeg not found. Cannot concatenate audio.")
            return None

    def _write_video_only_output(self, source_video: str, output_video: str) -> bool:
        """Fallback writer: produce a playable video-only output when audio handling fails."""
        if not source_video or not os.path.exists(source_video):
            print(f"[ERROR] Video-only fallback source missing: {source_video}")
            return False

        if output_video and os.path.exists(output_video):
            try:
                os.remove(output_video)
            except OSError:
                pass

        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            source_video,
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-an",
            "-y",
            output_video,
        ]

        try:
            subprocess.run(args, check=True)
            print(
                f"[WARN] Audio processing failed; emitted video-only output: {output_video}"
            )
            return True
        except Exception as e:
            print(f"[ERROR] Video-only remux fallback failed: {e}")
            return False

    def _concatenate_segments_video_only(
        self, list_file_path: str, final_file_path: str
    ) -> bool:
        """Fallback concatenation for segment mode when audio concat fails."""
        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            list_file_path,
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-an",
            "-y",
            final_file_path,
        ]

        try:
            subprocess.run(args, check=True)
            print(
                f"[WARN] Segment audio concat failed; emitted video-only output: {final_file_path}"
            )
            return True
        except Exception as e:
            print(f"[ERROR] Segment video-only fallback concat failed: {e}")
            return False

    def _attempt_segment_video_only_fallback(
        self, list_file_path: str, final_file_path: str, failure_message: str
    ) -> bool:
        """Try segment video-only concat fallback and show UI error if it fails."""
        print("[WARN] Attempting segment video-only fallback concatenation...")
        if self._concatenate_segments_video_only(list_file_path, final_file_path):
            return True

        self.main_window.display_messagebox_signal.emit(
            "Recording Error",
            failure_message,
            self.main_window,
        )
        return False

    def _rebuild_segment_audio_if_needed(self, segment_num: int) -> None:
        """Rebuild current segment audio from kept frame ranges when frames were skipped."""
        if not (
            self.total_skipped_frames > 0
            and self.temp_segment_files
            and self.current_segment_index >= 0
            and self.current_segment_index < len(self.segments_to_process)
        ):
            return

        current_segment_path = self.temp_segment_files[-1]
        if not (
            os.path.exists(current_segment_path)
            and os.path.getsize(current_segment_path) > 0
            and self.segment_temp_dir
        ):
            return

        start_frame, end_frame = self.segments_to_process[self.current_segment_index]
        actual_end_frame = (
            self.last_displayed_frame
            if self.last_displayed_frame is not None
            else end_frame
        )

        if actual_end_frame < start_frame:
            print(
                f"[WARN] Segment {segment_num}: invalid frame range for audio correction ({start_frame}..{actual_end_frame})."
            )
            return

        temp_audio_dir = os.path.join(
            self.segment_temp_dir,
            f"segment_audio_{self.current_segment_index:03d}_{uuid.uuid4().hex}",
        )
        os.makedirs(temp_audio_dir, exist_ok=True)

        previous_start_frame = getattr(self, "processing_start_frame", 0)
        try:
            self.processing_start_frame = start_frame
            keep_segments = self._identify_frame_segments(actual_end_frame)
        finally:
            self.processing_start_frame = previous_start_frame

        try:
            print(
                f"[INFO] Segment {segment_num}: rebuilding audio for skipped frames "
                f"(manual dropped={self.manual_dropped_skip_count}, read errors={self.read_error_skip_count})."
            )
            audio_ok, audio_files = self._extract_audio_segments(
                keep_segments, temp_audio_dir
            )
            if not (audio_ok and audio_files):
                print(
                    f"[WARN] Segment {segment_num}: audio extraction failed during skip correction, keeping original segment audio."
                )
                return

            corrected_audio = self._concatenate_audio_segments(
                audio_files, temp_audio_dir
            )
            if not corrected_audio:
                print(
                    f"[WARN] Segment {segment_num}: corrected audio concatenation failed, keeping original segment audio."
                )
                return

            remuxed_segment_path = os.path.join(
                self.segment_temp_dir,
                f"segment_{self.current_segment_index:03d}_synced.mp4",
            )
            args = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                current_segment_path,
                "-i",
                corrected_audio,
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                *VideoProcessor._pad_audio_to_video_args(
                    self.frames_written / self.fps
                ),
                "-y",
                remuxed_segment_path,
            ]
            subprocess.run(args, check=True)
            os.replace(remuxed_segment_path, current_segment_path)
            print(
                f"[INFO] Segment {segment_num}: rebuilt audio after skipping {self.total_skipped_frames} frame(s)."
            )
        except Exception as e:
            print(
                f"[WARN] Segment {segment_num}: failed to rebuild synced audio ({e}), keeping original segment audio."
            )
        finally:
            shutil.rmtree(temp_audio_dir, ignore_errors=True)

    def _auto_save_workspace_for_output(self, final_file_path: str) -> None:
        """Save the workspace next to a finished recording, and last_workspace."""
        if not final_file_path:
            return

        if self.main_window.control.get("AutoSaveWorkspaceToggle"):
            try:
                save_load_actions.save_current_workspace(
                    self.main_window, f"{final_file_path}.json"
                )
            except Exception as e:
                print(f"[WARN] Failed to auto-save workspace after recording: {e}")

        if self.main_window.control.get("AutoSaveLastWorkspaceToggle"):
            try:
                last_path = getattr(
                    self.main_window,
                    "last_workspace_path",
                    self.main_window.project_root_path / "last_workspace.json",
                )
                save_load_actions.save_current_workspace(
                    self.main_window, str(last_path)
                )
            except Exception as e:
                print(
                    f"[WARN] Failed to auto-save last_workspace.json after recording: {e}"
                )

    def _finish_recording_writer(
        self, *, discard: bool = False, stall_timeout: float = 60.0
    ) -> None:
        """Hand the stdin of FFmpeg back, so that it can be closed."""
        writer, self._recording_writer = self._recording_writer, None
        if writer is None:
            return
        writer.finish(discard=discard, stall_timeout=stall_timeout)
        self.frames_written = writer.frames_written
        self.last_displayed_frame = writer.last_frame_number

    def _start_recording_journal(self) -> None:
        self._recording_journal = None
        try:
            self._recording_journal = recording_recovery.RecordingJournal(
                self.temp_file,
                media_path=str(self.media_path),
                output_path=self._default_recording_output_path(),
                start_time_sec=self.play_start_time,
                first_frame=self.next_frame_to_display,
                fps=self.fps,
            )
        except Exception as e:
            print(f"[WARN] This recording cannot be recovered if it is cut short: {e}")

    def _release_temp_recording(self, keep: bool = False) -> None:
        """Forget the temporary recording, deleting its files unless *keep*."""
        if self.temp_file and not keep:
            recording_recovery.remove(self.temp_file)
        self.temp_file = ""
        self._recording_journal = None

    def _default_recording_output_path(self) -> str:
        was_triggered_by_job = getattr(self, "triggered_by_job_manager", False)
        job_name = (
            getattr(self.main_window, "current_job_name", None)
            if was_triggered_by_job
            else None
        )
        use_job_name = (
            getattr(self.main_window, "use_job_name_for_output", False)
            if was_triggered_by_job
            else False
        )
        output_file_name = (
            getattr(self.main_window, "output_file_name", None)
            if was_triggered_by_job
            else None
        )

        job_name, output_file_name = self._apply_job_timestamp_to_output_name(
            was_triggered_by_job,
            job_name,
            use_job_name,
            output_file_name,
        )

        # Per-embedding recordings resolve a sub-folder at start.
        output_folder = (
            str(getattr(self, "active_output_folder", "") or "").strip()
            or str(self.main_window.control.get("OutputMediaFolder", "")).strip()
        )

        return misc_helpers.get_output_file_path(
            self.media_path,
            output_folder,
            job_name=job_name,
            use_job_name_for_output=use_job_name,
            output_file_name=output_file_name,
        )

    def _finalize_default_style_recording(self):
        """Finalizes a successful default-style recording (adds audio, cleans up)."""
        print("[INFO] Finalizing default-style recording...")
        temp_audio_dir: str | None = None
        saved_output_path = ""

        # Check if processing stopped due to error limit
        if self.stopped_by_error_limit:
            print(
                f"[WARN] Recording stopped due to excessive consecutive read errors ({self.consecutive_read_errors}). "
                f"Output will be saved with '_incomplete' suffix. Total skipped frames: {self.total_skipped_frames}."
            )

        try:
            self.processing = False  # Stop metronome

            # 1. Stop timers and any residual audio subprocess
            self.gpu_memory_update_timer.stop()
            self.preroll_timer.stop()
            self.stop_live_sound()
            self._stop_recording_ffmpeg_input_stream()

            # 2. Release capture early to unblock the feeder.
            print("[INFO] Releasing media capture to unblock feeder thread...")
            if self.media_capture:
                misc_helpers.release_capture(self.media_capture)
                self.media_capture = None

            # 3. Wait for the feeder thread to exit fully.
            print("[INFO] Waiting for feeder thread to complete...")
            if self.feeder_thread and self.feeder_thread.is_alive():
                self.feeder_thread.join(timeout=3.0)
                if self.feeder_thread.is_alive():
                    print(
                        "[WARN] Feeder thread did not exit cleanly during finalization."
                    )
            self.feeder_thread = None
            print("[INFO] Feeder thread joined.")

            self._join_detection_pipeline_thread()

            # 4. Clear buffers and join worker threads.
            self._clear_frames_to_display_and_profiles()
            self._clear_frame_and_raw_queues()
            print("[INFO] Waiting for final worker threads...")
            self.join_and_clear_threads()
            print("[INFO] Worker threads joined.")

            # 6. Finalize FFmpeg (close stdin, wait for file to be written)
            if self.recording_sp:
                self._finish_recording_writer()
                if self.recording_sp.stdin and not self.recording_sp.stdin.closed:
                    try:
                        print("[INFO] Closing FFmpeg stdin...")
                        self.recording_sp.stdin.close()
                    except OSError as e:
                        print(
                            f"[WARN] Error closing FFmpeg stdin during finalization: {e}"
                        )
                # VP-29: Mark recording stopped early.
                self.recording = False
                print("[INFO] Waiting for FFmpeg subprocess to finish writing...")
                try:
                    wait_while_working(self.recording_sp)
                    print("[INFO] FFmpeg subprocess finished.")
                except subprocess.TimeoutExpired:
                    print(
                        "[WARN] FFmpeg subprocess timed out during finalization, killing."
                    )
                    self.recording_sp.kill()
                    self.recording_sp.wait()
                except Exception as e:
                    print(
                        f"[ERROR] Error waiting for FFmpeg subprocess during finalization: {e}"
                    )
                self.recording_sp = None

            # 7. Calculate audio segment times
            end_frame_for_calc = min(
                self.next_frame_to_display, self.max_frame_number + 1
            )
            # Use frames actually written to FFmpeg for robust A/V timing.
            actual_frames_processed = max(0, int(self.frames_written))
            self.play_end_time = (
                self.play_start_time + float(actual_frames_processed / float(self.fps))
                if self.fps > 0
                else self.play_start_time
            )
            print(
                f"[INFO] Calculated recording end time: {self.play_end_time:.3f}s "
                f"(Frame {end_frame_for_calc}, skipped {self.total_skipped_frames}, "
                f"actual {actual_frames_processed})"
            )

            # 8. Audio Merging
            recorded_output_path = ""
            if self.play_end_time <= self.play_start_time:
                print("[WARN] Recording produced no frames. Skipping audio merge.")
                common_widget_actions.create_and_show_toast_message(
                    self.main_window,
                    "No Video Created",
                    "Recording produced no frames, so no video file was saved.",
                    style_type="warning",
                )
                self._release_temp_recording()
            elif (
                self.temp_file
                and os.path.exists(self.temp_file)
                and os.path.getsize(self.temp_file) > 0
            ):
                # 5a. Determine final output path
                final_file_path = self._default_recording_output_path()

                has_real_read_errors = (
                    self.read_error_skip_count > 0
                    or int(self.consecutive_read_errors) > 0
                )
                if (
                    self.stopped_by_error_limit
                    and has_real_read_errors
                    and not self.tail_force_finalize_due_to_stall
                ):
                    path_obj = Path(final_file_path)
                    final_file_path = str(
                        path_obj.parent / f"{path_obj.stem}_incomplete{path_obj.suffix}"
                    )
                    print(
                        f"[WARN] Output marked as incomplete due to excessive read errors: {final_file_path}"
                    )

                recorded_output_path = final_file_path
                output_dir = os.path.dirname(final_file_path)
                if output_dir and not os.path.exists(output_dir):
                    os.makedirs(output_dir, exist_ok=True)

                if Path(final_file_path).is_file():
                    try:
                        os.remove(final_file_path)
                    except OSError:
                        pass

                # 5b. Run FFmpeg audio merge command
                print("[INFO] Adding audio (default-style merge)...")
                try:
                    if self.total_skipped_frames > 0:
                        print(
                            "[INFO] Rebuilding audio because frames were skipped "
                            f"(manual dropped={self.manual_dropped_skip_count}, read errors={self.read_error_skip_count})."
                        )
                        temp_audio_root = os.path.join(
                            os.path.dirname(self.temp_file), "temp_audio"
                        )
                        temp_audio_dir = os.path.join(
                            temp_audio_root,
                            f"{Path(self.temp_file).stem}_{uuid.uuid4().hex}",
                        )
                        os.makedirs(temp_audio_dir, exist_ok=True)

                        # Convert skipped frame map into keep-ranges, then extract and concat audio.
                        start_frame_for_calc = (
                            getattr(self, "processing_start_frame", 0) or 0
                        )
                        actual_end_frame = (
                            self.last_displayed_frame
                            if self.last_displayed_frame is not None
                            else end_frame_for_calc - 1
                        )
                        if actual_end_frame < start_frame_for_calc:
                            raise RuntimeError(
                                f"invalid frame boundaries: start={start_frame_for_calc}, end={actual_end_frame}"
                            )
                        segments = self._identify_frame_segments(actual_end_frame)
                        audio_ok, audio_files = self._extract_audio_segments(
                            segments,
                            temp_audio_dir,
                            frame_origin=start_frame_for_calc,
                            time_offset_sec=self.play_start_time,
                        )
                        if not audio_ok or not audio_files:
                            raise RuntimeError("failed to extract segmented audio")

                        final_audio_path = self._concatenate_audio_segments(
                            audio_files, temp_audio_dir
                        )
                        if not final_audio_path:
                            raise RuntimeError("failed to concatenate segmented audio")

                        args = [
                            "ffmpeg",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-i",
                            self.temp_file,
                            "-i",
                            final_audio_path,
                            "-c:v",
                            "copy",
                            "-c:a",
                            "aac",
                            "-b:a",
                            "192k",
                            "-map",
                            "0:v:0",
                            "-map",
                            "1:a:0",
                            *VideoProcessor._pad_audio_to_video_args(
                                self.play_end_time - self.play_start_time
                            ),
                            final_file_path,
                        ]
                    else:
                        args = [
                            "ffmpeg",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-i",
                            self.temp_file,
                            "-ss",
                            str(self.play_start_time),
                            "-to",
                            str(self.play_end_time),
                            "-i",
                            self.media_path,
                            "-c:v",
                            "copy",
                            "-c:a",
                            "aac",
                            "-map",
                            "0:v:0",
                            "-map",
                            "1:a:0?",
                            *VideoProcessor._pad_audio_to_video_args(
                                self.play_end_time - self.play_start_time
                            ),
                            # REMOVED: "-af", "aresample=async=1000" (Breaks CFR sync and incompatible with -c:a copy)
                            final_file_path,
                        ]

                    subprocess.run(args, check=True)
                    print(
                        f"[INFO] --- Successfully created final video: {final_file_path} ---"
                    )
                    common_widget_actions.create_and_show_toast_message(
                        self.main_window,
                        "Video Saved",
                        f"Saved video to file: {final_file_path}",
                    )
                    saved_output_path = final_file_path
                    self._run_post_record_passes(final_file_path)
                except Exception as e:
                    print(f"[ERROR] Audio merge failed: {e}")
                    if self.temp_file and os.path.exists(self.temp_file):
                        print(
                            "[WARN] Falling back to video-only output for default-style recording."
                        )
                        if self._write_video_only_output(
                            self.temp_file, final_file_path
                        ):
                            print(
                                f"[INFO] --- Video-only fallback succeeded: {final_file_path} ---"
                            )
                            common_widget_actions.create_and_show_toast_message(
                                self.main_window,
                                "Video Saved",
                                f"Saved video to file (without audio): {final_file_path}",
                            )
                            saved_output_path = final_file_path
                            self._run_post_record_passes(final_file_path)
                        else:
                            self.main_window.display_messagebox_signal.emit(
                                "Recording Error",
                                f"Audio merge failed and video-only fallback also failed:\n{e}"
                                + (
                                    "\n\nThe recording is kept and will be offered "
                                    "the next time VisoMaster starts."
                                    if self._recording_journal is not None
                                    else ""
                                ),
                                self.main_window,
                            )
                finally:
                    self._release_temp_recording(
                        keep=not saved_output_path
                        and self._recording_journal is not None
                    )
                    if temp_audio_dir and os.path.isdir(temp_audio_dir):
                        try:
                            shutil.rmtree(temp_audio_dir, ignore_errors=True)
                        except OSError:
                            pass
                    temp_audio_dir = None
            else:
                self._release_temp_recording()

            # 6. Final Timing and Logging
            self.end_time = time.perf_counter()
            processing_time_sec = self.end_time - self.start_time
            try:
                start_frame_num = getattr(
                    self, "processing_start_frame", end_frame_for_calc
                )
                num_frames_processed = end_frame_for_calc - start_frame_num
                if num_frames_processed < 0:
                    num_frames_processed = 0
            except Exception:
                num_frames_processed = 0
            self._log_processing_summary(processing_time_sec, num_frames_processed)

            # AutoSave the workspace next to the saved video, if any.
            if saved_output_path:
                self._auto_save_workspace_for_output(saved_output_path)

            # 8b. Reopen media capture AFTER FFmpeg audio merge.
            if self.file_type == "video" and self.media_path:
                last_processed = self.next_frame_to_display - 1
                start_frame = getattr(self, "processing_start_frame", 0)
                if (
                    self._used_ffmpeg_cap
                    and self.fps > 0
                    and self.recording_source_fps > 0
                ):
                    last_processed = self.output_to_source_frame(last_processed)
                reset_frame = max(start_frame, last_processed)
                src_slider_max = self.main_window.videoSeekSlider.maximum()
                reset_frame = min(reset_frame, src_slider_max)
                if self._reopen_video_capture(reset_frame):
                    self._restore_source_frame_state_after_capture_reopen()
                    self.main_window.videoSeekSlider.blockSignals(True)
                    self.main_window.videoSeekSlider.setValue(reset_frame)
                    self.main_window.videoSeekSlider.blockSignals(False)
                else:
                    print("[WARN] Failed to re-open media capture after recording.")

        except Exception as e:
            print(f"[ERROR] Exception during _finalize_default_style_recording: {e}")

        finally:
            # 10. Reset State and UI
            self.recording = False
            self.processing = False
            self.is_processing_segments = False
            self._used_ffmpeg_cap = False
            self.tail_pending_stall_start_sec = 0.0
            self.tail_force_finalize_due_to_stall = False

            layout_actions.enable_all_parameters_and_control_widget(self.main_window)
            video_control_actions.reset_media_buttons(self.main_window)

            print("[INFO] Clearing GPU Cache.")
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            gc.collect()

            try:
                self.disable_virtualcam()
            except Exception:
                pass

            if (
                self.main_window.control.get("OpenOutputToggle")
                and not self.triggered_by_job_manager
            ):
                try:
                    list_view_actions.open_output_media_folder(
                        self.main_window, select_file=recorded_output_path
                    )
                except Exception:
                    pass

            print("[INFO] Default-style recording finalized.")
            self.processing_stopped_signal.emit()

    # --- Virtual Camera Methods ---

    def enable_virtualcam(self, backend=False):
        """Starts the pyvirtualcam device."""
        self._virtcam_error_latch = False

        # Guard: Only run if the user has actually enabled the virtual cam
        if not self.main_window.control.get("SendVirtCamFramesEnableToggle", False):
            # Ensure it's also disabled if the toggle is off
            self.disable_virtualcam()
            return

        if not self.media_capture and not isinstance(self.current_frame, numpy.ndarray):
            print("[WARN] Cannot enable virtual camera without media loaded.")
            return

        frame_height, frame_width = 0, 0
        current_fps = self.fps if self.fps > 0 else 30

        if (
            isinstance(self.current_frame, numpy.ndarray)
            and self.current_frame.ndim == 3
        ):
            frame_height, frame_width, _ = self.current_frame.shape
        elif self.media_capture and self.media_capture.isOpened():
            frame_height = int(
                misc_helpers.capture_get_prop(
                    self.media_capture, cv2.CAP_PROP_FRAME_HEIGHT
                )
            )
            frame_width = int(
                misc_helpers.capture_get_prop(
                    self.media_capture, cv2.CAP_PROP_FRAME_WIDTH
                )
            )
            if current_fps == 30:
                cap_fps_v = misc_helpers.capture_get_prop(
                    self.media_capture, cv2.CAP_PROP_FPS
                )
                current_fps = cap_fps_v if cap_fps_v > 0 else 30

        if frame_width <= 0 or frame_height <= 0:
            print(
                f"[ERROR] Cannot enable virtual camera: Invalid dimensions ({frame_width}x{frame_height})."
            )
            return

        self.disable_virtualcam()  # Close existing cam first

        # OBS Virtual Camera (and some other backends) uses a Windows kernel-mode
        # virtual device.  If a new pyvirtualcam.Camera() is opened immediately
        # after close(), the driver has not yet fully released the handle and the
        # new connection is silently ignored by OBS — producing the symptom where
        # the virtual cam appears to stop and cannot be reactivated without
        # switching to another cam and back.  A short settling delay eliminates
        # this race condition.
        time.sleep(0.15)

        backend_to_use = backend or self.main_window.control["VirtCamBackendSelection"]
        print(
            f"[INFO] Enabling virtual camera: {frame_width}x{frame_height} @ {int(current_fps)}fps, Backend: {backend_to_use}, Format: BGR"
        )

        for attempt in range(2):
            try:
                self.virtcam = pyvirtualcam.Camera(
                    width=frame_width,
                    height=frame_height,
                    fps=int(current_fps),
                    backend=backend_to_use,
                    fmt=pyvirtualcam.PixelFormat.BGR,  # Processed frame is BGR
                )
                print(f"[INFO] Virtual camera '{self.virtcam.device}' started.")
                break  # success — exit retry loop
            except Exception as e:
                if attempt == 0:
                    # First attempt failed (driver may still be releasing the handle).
                    # Wait longer and try once more before giving up.
                    print(
                        f"[WARN] Virtual camera open failed (attempt 1): {e}. Retrying in 500 ms…"
                    )
                    time.sleep(0.5)
                else:
                    print(f"[ERROR] Failed to enable virtual camera: {e}")
                    self.virtcam = None
                    self._virtcam_error_latch = True

    def disable_virtualcam(self):
        """Stops the pyvirtualcam device."""
        self._virtcam_error_latch = False

        if self.virtcam:
            print(f"[INFO] Disabling virtual camera '{self.virtcam.device}'.")
            try:
                self.virtcam.close()
            except Exception as e:
                print(f"[WARN] Error closing virtual camera: {e}")
            self.virtcam = None

    # --- Multi-Segment Recording Methods ---

    def start_multi_segment_recording(
        self, segments: list[tuple[int, int]], triggered_by_job_manager: bool = False
    ):
        """
        Initializes and starts a multi-segment recording job.

        :param segments: A list of (start_frame, end_frame) tuples.
        :param triggered_by_job_manager: Flag for Job Manager integration.
        """

        # 1. Guards
        if self.processing or self.is_processing_segments:
            print(
                "[WARN] Attempted to start segment recording while already processing."
            )
            return

        if self.file_type != "video":
            print("[ERROR] Multi-segment recording only supported for video files.")
            return
        if not segments:
            print("[ERROR] No segments provided for multi-segment recording.")
            return
        if not (self.media_capture and self.media_capture.isOpened()):
            print("[ERROR] Video source not open for multi-segment recording.")
            return

        print("[INFO] --- Initializing multi-segment recording... ---")

        # 2. Set State Flags
        self.is_processing_segments = True
        self.recording = False
        self.processing = True  # Master flag
        graphics_view_actions.start_playback_fps_preview_session(self.main_window)
        self.triggered_by_job_manager = triggered_by_job_manager
        self.stopped_by_error_limit = False  # Reset error limit flag for new processing
        # Ensure all elements in 'segments' are strictly tuples of integers.
        sanitized_segments = []
        for seg in segments:
            try:
                # Convert list to tuple and ensure elements are ints
                sanitized_segments.append((int(seg[0]), int(seg[1])))
            except (IndexError, TypeError, ValueError) as e:
                print(f"[WARN] Ignoring malformed segment {seg}: {e}")

        self.segments_to_process = sorted(sanitized_segments)
        self.current_segment_index = -1
        self.temp_segment_files = []
        self.segment_temp_dir = None
        output_folder = str(
            self.main_window.control.get("OutputMediaFolder", "")
        ).strip()
        if self.main_window.control.get("OutputToTargetLocationToggle", False):
            output_folder = os.path.dirname(str(self.media_path))
        if self.main_window.control.get("ClusterOutputBySourceToggle", False):
            target_face_button = getattr(
                self.main_window, "cur_selected_target_face_button", None
            )
            assigned_embeddings = (
                getattr(target_face_button, "assigned_merged_embeddings", None)
                if target_face_button
                else None
            )
            embedding_id = (
                next(iter(assigned_embeddings), None) if assigned_embeddings else None
            )
            embedding_button = (
                self.main_window.merged_embeddings.get(embedding_id)
                if embedding_id is not None
                else None
            )
            embedding_name = (
                str(getattr(embedding_button, "embedding_name", "")).strip()
                if embedding_button is not None
                else ""
            )
            if embedding_name:
                output_folder = os.path.join(output_folder, embedding_name)
        self.active_output_folder = output_folder

        # 3. Disable UI
        if not self.main_window.control["KeepControlsToggle"]:
            layout_actions.disable_all_parameters_and_control_widget(self.main_window)

        # 4. Create Temp Directory
        try:
            base_temp_dir = os.path.join(os.getcwd(), "temp_files", "segments")
            os.makedirs(base_temp_dir, exist_ok=True)
            unique_id = uuid.uuid4()
            self.segment_temp_dir = os.path.join(base_temp_dir, f"run_{unique_id}")
            os.makedirs(self.segment_temp_dir, exist_ok=True)
            print(
                f"[INFO] Created temporary directory for segments: {self.segment_temp_dir}"
            )
        except Exception as e:
            print(f"[ERROR] Failed to create temporary directory: {e}")
            self.main_window.display_messagebox_signal.emit(
                "File System Error",
                f"Failed to create temporary directory:\n{e}",
                self.main_window,
            )
            self.stop_processing()
            return

        # 5. Start Process
        self.start_time = time.perf_counter()
        self.playback_frames_displayed = 0

        # 6. Start the first segment
        self.process_next_segment()

    def process_next_segment(self):
        """
        Sets up and starts processing for the *next* segment in the list.
        This function is called iteratively by stop_current_segment.
        """

        # 1. Increment segment index
        self.current_segment_index += 1
        segment_num = self.current_segment_index + 1

        # 2. Check if all segments are done
        if self.current_segment_index >= len(self.segments_to_process):
            print("[INFO] All segments processed.")
            self.finalize_segment_concatenation()
            return

        # 3. Get segment details
        start_frame, end_frame = self.segments_to_process[self.current_segment_index]
        print(
            f"[INFO] --- Starting Segment {segment_num}/{len(self.segments_to_process)} (Frames: {start_frame} - {end_frame}) ---"
        )
        self.current_segment_end_frame = end_frame

        if not self.media_capture or not self.media_capture.isOpened():
            print(
                f"[ERROR] Media capture not available for seeking to segment {segment_num}."
            )
            self.stop_processing()
            return

        # 4. Seek to the start frame of the segment
        print(f"[INFO] Seeking to start frame {start_frame}...")
        misc_helpers.seek_frame(self.media_capture, start_frame)

        # --- CRITICAL CHANGE: Apply Global Resize here too ---
        target_height = self._get_target_input_height()
        # -----------------------------------------------------

        ret, frame_bgr = misc_helpers.read_frame(
            self.media_capture,
            self.media_rotation,
            preview_target_height=target_height,  # <--- Used to be None
            upscaler=self._input_upscaler(),
        )
        if ret:
            self.current_frame = misc_helpers.bgr_uint8_to_rgb_contiguous(frame_bgr)
            # Must re-set position, as read() advances it
            misc_helpers.seek_frame(self.media_capture, start_frame)
            self.current_frame_number = start_frame
            self.next_frame_to_display = start_frame
            # Update slider for visual feedback
            self.main_window.videoSeekSlider.blockSignals(True)
            self.main_window.videoSeekSlider.setValue(start_frame)
            self.main_window.videoSeekSlider.blockSignals(False)
        else:
            print(
                f"[ERROR] Could not read frame {start_frame} at start of segment {segment_num}. Aborting."
            )
            self.stop_processing()
            return

        # 5. Clear containers AND START WORKER POOL for the new segment
        self._clear_frames_to_display_and_profiles()
        self._clear_frame_and_raw_queues()

        print(
            f"[INFO] Starting {self.num_threads} persistent worker thread(s) for segment..."
        )
        # Ensure old workers are cleaned up (if present)
        self.join_and_clear_threads()
        self._join_detection_pipeline_thread()
        self.worker_threads = []
        self._rebuild_frame_queue_from_control()
        self._spawn_worker_pool()

        # 6. Setup FFmpeg subprocess for this segment
        # create_ffmpeg_subprocess uses self.current_frame.shape (and PERF-018 decouple)
        # so stdin -s matches the resized dimensions from step 4 + enhancer + record target.
        temp_segment_filename = f"segment_{self.current_segment_index:03d}.mp4"
        temp_segment_path = os.path.join(self.segment_temp_dir, temp_segment_filename)
        self.temp_segment_files.append(temp_segment_path)

        if not self.create_ffmpeg_subprocess(output_filename=temp_segment_path):
            print(
                f"[ERROR] Failed to create ffmpeg subprocess for segment {segment_num}. Aborting."
            )
            self.stop_processing()
            return

        # 7. Synchronously process the first frame of the segment
        # VP-15: Use synchronous=True so the first frame is fully processed and the
        # single_frame_processed_signal has fired before the metronome starts.
        # This prevents the metronome from ticking before any frame is in frames_to_display.
        current_start_frame = self.current_frame_number
        print(
            f"[INFO] Sync: Synchronously processing first frame {current_start_frame} of segment..."
        )
        self._clear_frame_and_raw_queues()

        self.start_frame_worker(
            current_start_frame,
            self.current_frame,
            is_single_frame=True,
            synchronous=True,
        )

        # 8. Update counters
        # self.current_frame_number was set to start_frame (e.g., 100)
        # We must increment it so the *next* read is correct (e.g., 101)
        self.current_frame_number += 1

        # 9. Start Metronome ET Feeder
        target_fps = 9999.0  # Always max speed for segments
        is_first = self.current_segment_index == 0

        # Start the feeder thread
        with self.state_lock:
            self.feeder_parameters = self.main_window.parameters.copy()
            self.feeder_control = self.main_window.control.copy()
        self.sync_feeder_ui_face_flags_from_main_window()
        self.clear_recognition_embedding_cache()
        print(
            f"[INFO] Starting feeder thread (Mode: segment {self.current_segment_index})..."
        )
        self._start_detection_pipeline_thread()
        self.feeder_thread = threading.Thread(target=self._feeder_loop, daemon=True)
        self.feeder_thread.start()

        # Start the display metronome
        self._start_metronome(target_fps, is_first_start=is_first)

    def stop_current_segment(self):
        """
        Stops processing the *current* segment, finalizes its file,
        and triggers the next segment or final concatenation.
        """
        if not self.is_processing_segments:
            print("[WARN] stop_current_segment called but not processing segments.")
            return

        segment_num = self.current_segment_index + 1
        print(f"[INFO] --- Stopping Segment {segment_num} --- ")

        # 1. Stop timers
        self.gpu_memory_update_timer.stop()

        # 2a. Wait for the feeder thread
        print(f"[INFO] Waiting for feeder thread from segment {segment_num}...")
        if self.feeder_thread and self.feeder_thread.is_alive():
            self.feeder_thread.join(timeout=2.0)

            # VP-26: If the join timed out, abort rather than proceeding with two live feeders.
            if self.feeder_thread.is_alive():
                print(
                    f"[ERROR] Feeder thread from segment {segment_num} did not join within timeout. Aborting segment processing."
                )
                self.feeder_thread = None
                self.stop_processing()
                return
            else:
                print("[INFO] Feeder thread joined.")

        else:
            # This case is normal if the feeder finished its work very quickly
            print("[INFO] Feeder thread was already finished.")

        self.feeder_thread = None

        self._join_detection_pipeline_thread()

        # 2b. Wait for workers
        print(f"[INFO] Waiting for workers from segment {segment_num}...")
        self.join_and_clear_threads()
        print("[INFO] Workers joined.")
        self._clear_frames_to_display_and_profiles()

        # 3. Finalize FFmpeg for this segment
        if self.recording_sp:
            self._finish_recording_writer()
            if self.recording_sp.stdin and not self.recording_sp.stdin.closed:
                try:
                    print(f"[INFO] Closing FFmpeg stdin for segment {segment_num}...")
                    self.recording_sp.stdin.close()
                except OSError as e:
                    print(
                        f"[WARN] Error closing FFmpeg stdin for segment {segment_num}: {e}"
                    )
            print(
                f"[INFO] Waiting for FFmpeg subprocess (segment {segment_num}) to finish writing..."
            )
            try:
                wait_while_working(self.recording_sp)
                print(f"[INFO] FFmpeg subprocess (segment {segment_num}) finished.")
            except subprocess.TimeoutExpired:
                print(
                    f"[WARN] FFmpeg subprocess (segment {segment_num}) timed out, killing."
                )
                self.recording_sp.kill()
                self.recording_sp.wait()
            except Exception as e:
                print(
                    f"[ERROR] Error waiting for FFmpeg subprocess (segment {segment_num}): {e}"
                )
            self.recording_sp = None
        else:
            print(
                f"[WARN] No active FFmpeg subprocess found when stopping segment {segment_num}."
            )

        if self.temp_segment_files and not os.path.exists(self.temp_segment_files[-1]):
            print(
                f"[ERROR] Segment file '{self.temp_segment_files[-1]}' not found after processing segment {segment_num}."
            )

        # If frames were skipped in this segment, rebuild segment audio
        # from valid frame ranges so concatenated output stays in sync.
        self._rebuild_segment_audio_if_needed(segment_num)

        # 4. Process the *next* segment
        self.process_next_segment()

    def finalize_segment_concatenation(self):
        """Concatenates all valid temporary segment files into the final output file."""
        print("[INFO] --- Finalizing concatenation of segments... ---")

        # Check if processing stopped due to error limit
        if self.stopped_by_error_limit:
            print(
                f"[WARN] Segment recording stopped due to excessive consecutive read errors ({self.consecutive_read_errors}). "
                f"Output will be saved with '_incomplete' suffix. Total skipped frames: {self.total_skipped_frames}."
            )

        # Failsafe: If this is called while an ffmpeg process is still running
        if self.recording_sp:
            segment_num = self.current_segment_index + 1
            print(
                f"[INFO] Finalizing: Stopping active FFmpeg process for segment {segment_num}..."
            )
            self._finish_recording_writer()
            if self.recording_sp.stdin and not self.recording_sp.stdin.closed:
                try:
                    self.recording_sp.stdin.close()
                except OSError as e:
                    print(
                        f"[WARN] Error closing FFmpeg stdin during early finalization: {e}"
                    )
            try:
                wait_while_working(self.recording_sp)
                print(
                    f"[INFO] FFmpeg subprocess (segment {segment_num}) finished writing."
                )
            except subprocess.TimeoutExpired:
                print(
                    f"[WARN] FFmpeg subprocess (segment {segment_num}) timed out, killing."
                )
                self.recording_sp.kill()
                self.recording_sp.wait()
            except Exception as e:
                print(f"[ERROR] Error waiting for FFmpeg subprocess: {e}")
            self.recording_sp = None

        was_triggered_by_job = self.triggered_by_job_manager

        # 1. Reset state flags
        self.processing = False
        self.is_processing_segments = False
        self.recording = False

        # 2. Find all valid (non-empty) segment files
        valid_segment_files = [
            f
            for f in self.temp_segment_files
            if f and os.path.exists(f) and os.path.getsize(f) > 0
        ]

        if not valid_segment_files:
            print("[WARN] No valid temporary segment files found to concatenate.")
            common_widget_actions.create_and_show_toast_message(
                self.main_window,
                "No Video Created",
                "No valid recorded segments were found, so no video file was saved.",
                style_type="warning",
            )
            self._cleanup_temp_dir()
            layout_actions.enable_all_parameters_and_control_widget(self.main_window)
            video_control_actions.reset_media_buttons(self.main_window)
            self.segments_to_process = []
            self.current_segment_index = -1
            self.temp_segment_files = []
            self.triggered_by_job_manager = False
            self.active_output_folder = ""
            return

        # 3. Determine final output path
        job_name = (
            getattr(self.main_window, "current_job_name", None)
            if was_triggered_by_job
            else None
        )
        use_job_name = (
            getattr(self.main_window, "use_job_name_for_output", False)
            if was_triggered_by_job
            else False
        )
        output_file_name = (
            getattr(self.main_window, "output_file_name", None)
            if was_triggered_by_job
            else None
        )
        output_folder = self.active_output_folder

        job_name, output_file_name = self._apply_job_timestamp_to_output_name(
            was_triggered_by_job,
            job_name,
            use_job_name,
            output_file_name,
        )

        final_file_path = misc_helpers.get_output_file_path(
            self.media_path,
            output_folder,
            job_name=job_name,
            use_job_name_for_output=use_job_name,
            output_file_name=output_file_name,
        )

        # Add suffix if stopped due to error limit
        if self.stopped_by_error_limit:
            path_obj = Path(final_file_path)
            final_file_path = str(
                path_obj.parent / f"{path_obj.stem}_incomplete{path_obj.suffix}"
            )
            print(
                f"[WARN] Output marked as incomplete due to excessive read errors: {final_file_path}"
            )

        output_dir = os.path.dirname(final_file_path)

        # Check if output_dir is not an empty string before creating it
        if output_dir and not os.path.exists(output_dir):
            try:
                # Added exist_ok=True for thread-safety
                os.makedirs(output_dir, exist_ok=True)
                print(f"[INFO] Created output directory: {output_dir}")
            except OSError as e:
                print(f"[ERROR] Failed to create output directory {output_dir}: {e}")
                self.main_window.display_messagebox_signal.emit(
                    "File Error",
                    f"Could not create output directory:\n{output_dir}\n\n{e}",
                    self.main_window,
                )
                self._cleanup_temp_dir()
                layout_actions.enable_all_parameters_and_control_widget(
                    self.main_window
                )
                video_control_actions.reset_media_buttons(self.main_window)
                self.active_output_folder = ""
                return

        if Path(final_file_path).is_file():
            print(f"[INFO] Removing existing final file: {final_file_path}")
            try:
                os.remove(final_file_path)
            except OSError as e:
                print(f"[ERROR] Failed to remove existing file {final_file_path}: {e}")
                self.main_window.display_messagebox_signal.emit(
                    "File Error",
                    f"Could not delete existing file:\n{final_file_path}\n\n{e}",
                    self.main_window,
                )
                self._cleanup_temp_dir()
                layout_actions.enable_all_parameters_and_control_widget(
                    self.main_window
                )
                video_control_actions.reset_media_buttons(self.main_window)
                self.active_output_folder = ""
                return

        # 4. Create FFmpeg list file
        list_file_path = os.path.join(self.segment_temp_dir, "mylist.txt")
        concatenation_successful = False
        concat_args = []  # VP-33: initialise before try so except blocks can reference it safely
        try:
            print(f"[INFO] Creating ffmpeg list file: {list_file_path}")
            with open(list_file_path, "w", encoding="utf-8") as f_list:
                for segment_path in valid_segment_files:
                    abs_path = os.path.abspath(segment_path)
                    # FFmpeg concat requires forward slashes, even on Windows
                    formatted_path = abs_path.replace("\\", "/")
                    f_list.write(f"file '{formatted_path}'" + os.linesep)

            # 5. Run final concatenation command
            print(
                f"[INFO] Concatenating {len(valid_segment_files)} valid segments into {final_file_path}..."
            )
            concat_args = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                list_file_path,
                "-c:v",
                "copy",
                "-c:a",
                "copy",
                # REMOVED: "-af", "aresample=async=1000" (Breaks CFR sync and incompatible with -c:a copy)
                final_file_path,
            ]
            subprocess.run(concat_args, check=True)
            concatenation_successful = True
            log_prefix = "Job Manager: " if was_triggered_by_job else ""
            print(
                f"[INFO] --- {log_prefix}Successfully created final video: {final_file_path} ---"
            )
            self._run_post_record_passes(final_file_path)

        except subprocess.CalledProcessError as e:
            print(f"[ERROR] FFmpeg command failed during final concatenation: {e}")
            print(f"FFmpeg arguments: {' '.join(concat_args)}")
            if self._attempt_segment_video_only_fallback(
                list_file_path,
                final_file_path,
                f"FFmpeg command failed during concatenation:\n{e}\nCould not create final video.",
            ):
                concatenation_successful = True
                self._run_post_record_passes(final_file_path)
        except FileNotFoundError:
            print("[ERROR] FFmpeg not found. Ensure it's in your system PATH.")
            self.main_window.display_messagebox_signal.emit(
                "Recording Error", "FFmpeg not found.", self.main_window
            )
        except Exception as e:
            print(f"[ERROR] An unexpected error occurred during finalization: {e}")
            if self._attempt_segment_video_only_fallback(
                list_file_path,
                final_file_path,
                f"An unexpected error occurred:\n{e}",
            ):
                concatenation_successful = True
                self._run_post_record_passes(final_file_path)

        finally:
            # 6. Cleanup
            self._cleanup_temp_dir()

            # 7. Reset state
            self.segments_to_process = []
            self.current_segment_index = -1
            self.temp_segment_files = []
            self.current_segment_end_frame = None
            self.triggered_by_job_manager = False
            self.active_output_folder = ""
            print("[INFO] Clearing frame queue of residual pills...")
            self._clear_frame_and_raw_queues()

            # 8. Final timing
            self.end_time = time.perf_counter()
            processing_time_sec = self.end_time - self.start_time
            formatted_duration = self._format_duration(
                processing_time_sec
            )  # Use the new helper

            if concatenation_successful:
                self._auto_save_workspace_for_output(final_file_path)
                print(
                    f"[INFO] Total segment processing and concatenation finished in {formatted_duration}"
                )
                common_widget_actions.create_and_show_toast_message(
                    self.main_window,
                    "Video Saved",
                    f"Saved video to file: {final_file_path}",
                )
            else:
                print(
                    f"[WARN] Segment processing/concatenation failed after {formatted_duration}."
                )

            # 9. Final cleanup and UI reset
            print(
                "[INFO] Clearing GPU Cache and running garbage collection post-concatenation."
            )
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            except Exception as e:
                print(f"[WARN] Error clearing Torch cache: {e}")
            gc.collect()

            # Reset media capture
            if self.file_type == "video" and self.media_path:
                last_processed = self.next_frame_to_display - 1
                start_frame = getattr(self, "processing_start_frame", 0)
                current_slider_pos = max(start_frame, last_processed)
                current_slider_pos = min(current_slider_pos, self.max_frame_number)
                if self._reopen_video_capture(current_slider_pos):
                    self.main_window.videoSeekSlider.blockSignals(True)
                    self.main_window.videoSeekSlider.setValue(current_slider_pos)
                    self.main_window.videoSeekSlider.blockSignals(False)
                    print("[INFO] Video capture re-opened and seeked.")
                else:
                    print("[WARN] Failed to re-open media capture after segments.")
            elif self.file_type == "video":
                print("[WARN] media_path not set, cannot re-open video capture.")

            layout_actions.enable_all_parameters_and_control_widget(self.main_window)
            video_control_actions.reset_media_buttons(self.main_window)
            print("[INFO] Multi-segment processing flow finished.")

            if self.main_window.control["OpenOutputToggle"]:
                try:
                    list_view_actions.open_output_media_folder(
                        self.main_window, output_dir, select_file=final_file_path
                    )
                except Exception:
                    pass

            # Emit signal to notify JobProcessor that processing has finished SUCCESSFULLY
            print("[INFO] Emitting processing_stopped_signal (multi-segment success).")
            self.processing_stopped_signal.emit()

    def _cleanup_temp_dir(self):
        """Safely removes the temporary directory used for segments."""
        if self.segment_temp_dir and os.path.exists(self.segment_temp_dir):
            try:
                print(
                    f"[INFO] Cleaning up temporary segment directory: {self.segment_temp_dir}"
                )
                shutil.rmtree(self.segment_temp_dir, ignore_errors=True)
            except Exception as e:
                print(
                    f"[WARN] Failed to delete temporary directory {self.segment_temp_dir}: {e}"
                )
        self.segment_temp_dir = None

    # --- Audio Methods ---

    def _live_sound_args(self, seek_time: float, tempo: float) -> list[str]:
        """ffplay command whose first sound is the one of ``seek_time``.

        ffplay's -ss goes to the video key frame before the requested time and plays
        from there, up to several seconds early. "atrim" drops that part unheard.
        """
        filters = [
            f"volume={self.main_window.control['LiveSoundVolumeDecimalSlider']}",
            f"atempo={tempo}",
        ]
        start_times = misc_helpers.probe_video_start_times(str(self.media_path))
        if start_times is not None:
            # atrim counts with the timestamps of the file, -ss from its beginning.
            video_start, file_start = start_times
            sound_start = video_start + seek_time
            seek_time = max(0.0, sound_start - file_start)
            if sound_start > 0:
                filters.insert(0, f"atrim=start={sound_start:.6f}")
        return [
            "ffplay",
            "-vn",  # No video
            "-nodisp",
            "-stats",
            "-loglevel",
            "quiet",
            "-sync",
            "audio",
            "-af",
            ",".join(filters),
            "-i",
            str(self.media_path),
            "-ss",
            f"{seek_time:.6f}",
        ]

    def start_live_sound(self, at_frame: int | None = None):
        """Starts ffplay subprocess to play audio synced to the current frame.

        ``at_frame`` starts it at another frame of the pipeline while the preview keeps
        running, without moving the reader or the display.
        """
        # VP-13: Guard against a None media_capture (e.g. called after stop_processing).
        if not self.media_capture:
            print("[WARN] start_live_sound: media_capture is None, cannot start audio.")
            return

        if self.ffplay_sound_sp:
            self.stop_live_sound()

        if at_frame is None:
            anchor_fn = self._timeline_frame_from_ui()
            anchor_processing_fn = self._timeline_to_processing_frame(anchor_fn)
        else:
            anchor_processing_fn = int(at_frame)
            anchor_fn = self._processing_to_timeline_frame(anchor_processing_fn)
        cap_fps = misc_helpers.capture_get_prop(self.media_capture, cv2.CAP_PROP_FPS)
        try:
            cap_fps_f = float(cap_fps)
        except (TypeError, ValueError):
            cap_fps_f = 0.0
        if cap_fps_f <= 0:
            cap_fps_f = float(self.fps) if self.fps > 0 else 30.0
        if (
            at_frame is None
            and self.live_sound_seek_time is not None
            and not self.recording
        ):
            seek_time = float(self.live_sound_seek_time)
        else:
            seek_time = anchor_fn / cap_fps_f

        # Adjust audio speed if custom FPS is used
        fpsdiv = 1.0
        if (
            self.main_window.control["VideoPlaybackCustomFpsToggle"]
            and not self.recording
            and not self._preview_fps_cap_active
        ):
            fpsorig = misc_helpers.capture_get_prop(
                self.media_capture, cv2.CAP_PROP_FPS
            )
            fpscust = self.main_window.control["VideoPlaybackCustomFpsSlider"]
            if fpsorig > 0 and fpscust > 0:
                fpsdiv = fpscust / fpsorig
        if fpsdiv < 0.5:
            fpsdiv = 0.5  # Don't allow less than 0.5x speed

        fps_file = float(
            misc_helpers.capture_get_prop(self.media_capture, cv2.CAP_PROP_FPS) or 0.0
        )
        if fps_file <= 0:
            fps_file = float(self.fps) if self.fps > 0 else 30.0
        # Built before the clock starts: the first time it has to probe the file.
        args = self._live_sound_args(seek_time, fpsdiv)
        self._audio_sync_wall_t0 = time.perf_counter()
        self._audio_sync_anchor_fn = anchor_processing_fn
        if self._preview_fps_cap_active:
            # The pipeline uses capped/output-frame space while ffplay remains at
            # normal media speed. Advancing at the cap FPS represents the same time.
            self._audio_sync_fps_file = float(self.fps)
            self._audio_sync_rate = 1.0
        else:
            self._audio_sync_fps_file = fps_file
            self._audio_sync_rate = float(fpsdiv)

        if at_frame is None:
            self._move_playback_to_sound(anchor_fn, anchor_processing_fn)

        self.ffplay_sound_sp = subprocess.Popen(
            args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )

    def _move_playback_to_sound(
        self, anchor_fn: int, anchor_processing_fn: int
    ) -> None:
        """Put the reader and the display on the frame the live sound starts from."""
        _did_audio_realign = False
        with self.state_lock:
            self.next_frame_to_display = anchor_processing_fn
            cur = int(self.current_frame_number)
            if cur != anchor_processing_fn and not self._preview_fps_cap_active:
                self.current_frame_number = anchor_processing_fn
                try:
                    misc_helpers.seek_frame(self.media_capture, anchor_fn)
                except Exception as e:
                    print(
                        f"[WARN] audio-sync: could not realign capture to frame {anchor_fn}: {e}"
                    )
                else:
                    _did_audio_realign = True
        if _did_audio_realign:
            self._clear_sequential_detection_feed_state(reset_rr_assignments=False)
        self._audio_sync_last_seek_monotonic = 0.0

    def _start_synchronized_playback(self):
        """
        Starts the playback components (audio and video) in a synchronized manner.
        Called once the preroll buffer is filled.
        """
        # 1. Start audio (ffplay) *first*
        if self.main_window.liveSoundButton.isChecked() and not self.recording:
            print("[INFO] Starting audio subprocess (ffplay)...")
            self.start_live_sound()

            # 2. Start video (metronome) AFTER a delay
            # This is to allow ffplay time to initialize.
            AUDIO_STARTUP_LATENCY_MS = self._audio_start_delay_ms()
            print(
                f"[INFO] Waiting {AUDIO_STARTUP_LATENCY_MS}ms for audio to initialize..."
            )

            # Use the function with the clarified name
            QTimer.singleShot(
                AUDIO_STARTUP_LATENCY_MS,
                self._start_video_metronome_after_audio_delay,
            )

        else:
            # No audio, start video immediately
            print("[INFO] No audio. Starting video metronome immediately.")
            self._start_metronome(self.fps, is_first_start=True)

    def _start_video_metronome_after_audio_delay(self):
        """
        Slot for QTimer.singleShot.
        Starts the video metronome *after* the audio initialization delay has passed.
        """
        if not self.processing:  # Check in case the user stopped processing
            return
        print("[INFO] Audio startup delay complete. Starting video metronome.")
        if (
            self.main_window.control.get("VideoPlaybackAudioSyncPreviewToggle", False)
            and self.main_window.liveSoundButton.isChecked()
            and self._audio_sync_wall_t0 > 0.0
        ):
            anchor_fn = self._timeline_to_processing_frame(
                self._timeline_frame_from_ui()
            )
            self._audio_sync_anchor_fn = anchor_fn
            self._audio_sync_last_seek_monotonic = 0.0
            with self.state_lock:
                self.next_frame_to_display = anchor_fn
        self._start_metronome(self.fps, is_first_start=True)

    def stop_live_sound(self):
        """Stops the ffplay audio subprocess."""
        if self.ffplay_sound_sp:
            parent_pid = self.ffplay_sound_sp.pid
            try:
                # Kill parent and any child processes
                try:
                    parent_proc = psutil.Process(parent_pid)
                    children = parent_proc.children(recursive=True)
                    for child in children:
                        try:
                            child.kill()
                        except psutil.NoSuchProcess:
                            pass
                except psutil.NoSuchProcess:
                    pass

                self.ffplay_sound_sp.terminate()
                try:
                    self.ffplay_sound_sp.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.ffplay_sound_sp.kill()
            except psutil.NoSuchProcess:
                pass
            except Exception as e:
                print(f"[WARN] Error stopping live sound: {e}")

            self.ffplay_sound_sp = None

    # --- Webcam Methods ---

    def _selected_webcam_index(self) -> int:
        """Camera of the selected media card; 0 when no webcam card is selected."""
        button = getattr(self.main_window, "selected_video_button", None)
        if not getattr(button, "is_webcam", False):
            return 0
        return max(0, int(button.webcam_index))

    def process_webcam(self):
        """Starts the webcam stream using the unified metronome and User Settings."""
        self._wait_if_async_stop_pending()
        if self.processing:
            print("[WARN] Processing already active, cannot start webcam.")
            return
        if self.file_type != "webcam":
            print("[WARN] Process_webcam: Only applicable for webcam input.")
            return

        # The camera is the card picked in the media list, not a setting.
        webcam_index = self._selected_webcam_index()
        self.webcam_index = webcam_index

        # 1. Retrieve User Settings from the UI Control Dictionary
        try:
            # Resolution (String like "1920x1080")
            res_str = self.main_window.control.get("WebcamMaxResSelection", "1280x720")
            target_width, target_height = map(int, res_str.split("x"))

            # Backend (String like "DirectShow") -> Mapped to cv2 Constant
            backend_name = self.main_window.control.get(
                "WebcamBackendSelection", "Default"
            )
            backend_id = CAMERA_BACKENDS.get(backend_name, cv2.CAP_ANY)

            # FPS (String like "30")
            target_fps = int(self.main_window.control.get("WebCamMaxFPSSelection", 30))

        except Exception as e:
            print(
                f"[ERROR] Error parsing webcam settings: {e}. Falling back to defaults."
            )
            target_width, target_height = 1280, 720
            backend_id = cv2.CAP_ANY
            target_fps = 30

        print(
            f"[INFO] Init Webcam: Device={webcam_index}, Backend={backend_name}, Target={target_width}x{target_height} @ {target_fps}fps"
        )

        # 2. Initialize VideoCapture with the selected Backend (prevent race condition)
        reinitialize_needed = True

        if self.media_capture and self.media_capture.isOpened():
            selected_btn = getattr(self.main_window, "selected_video_button", None)
            if isinstance(
                selected_btn, widget_components.TargetMediaCardButton
            ) and getattr(selected_btn, "is_webcam", False):
                if (
                    selected_btn.webcam_index == webcam_index
                    and selected_btn.webcam_backend == backend_id
                ):
                    reinitialize_needed = False
                    print(
                        "[INFO] Reusing existing webcam capture to prevent hardware lock issues."
                    )

        if reinitialize_needed:
            if self.media_capture:
                misc_helpers.release_capture(self.media_capture)
                self.media_capture = None
                time.sleep(0.5)

            try:
                self.media_capture = cv2.VideoCapture(webcam_index, backend_id)
            except Exception as e:
                print(f"[ERROR] Failed to init webcam with backend {backend_name}: {e}")
                self.media_capture = cv2.VideoCapture(webcam_index)

        if not (self.media_capture and self.media_capture.isOpened()):
            print("[ERROR] Unable to open webcam source.")
            video_control_actions.reset_media_buttons(self.main_window)
            return

        # 3. Apply Configuration
        try:
            # Force MJPG to allow high framerate at high res (saves USB bandwidth)
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            self.media_capture.set(cv2.CAP_PROP_FOURCC, fourcc)
        except Exception:
            pass

        self.media_capture.set(cv2.CAP_PROP_FRAME_WIDTH, target_width)
        self.media_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, target_height)
        self.media_capture.set(cv2.CAP_PROP_FPS, target_fps)

        # 4. Verify actual resolution obtained
        actual_w = self.media_capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_h = self.media_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        print(
            f"[INFO] Webcam initialized at: {int(actual_w)}x{int(actual_h)} (Requested: {target_width}x{target_height})"
        )

        # Warn if the camera refused the resolution
        if int(actual_w) != target_width or int(actual_h) != target_height:
            print(
                f"[WARN] Camera did not accept requested resolution. Using {int(actual_w)}x{int(actual_h)}."
            )
            if int(actual_w) == 640 and backend_name != "DirectShow":
                print(
                    "[TIP] Try changing 'Webcam Backend' to 'DirectShow' in Settings to unlock HD."
                )

        print("[INFO] Starting webcam processing setup...")

        # 5. Set State Flags
        self.processing = True
        self.is_processing_segments = False
        self.recording = False
        graphics_view_actions.start_playback_fps_preview_session(self.main_window)
        self.sync_feeder_ui_face_flags_from_main_window()
        self.clear_recognition_embedding_cache()

        # 6. Clear Containers
        self._clear_frames_to_display_and_profiles()
        self.webcam_frames_to_display.queue.clear()
        self._clear_frame_and_raw_queues()

        # Feeder detection interval / smoothing state must not carry over from video sessions.
        self.current_frame_number = 0
        self.last_detected_faces.clear()
        self._smoothed_kps.clear()

        # 7. Start Metronome ET Feeder
        fps = self.media_capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30
        self.fps = fps

        print(f"[INFO] Webcam target FPS: {self.fps}")

        self.join_and_clear_threads()
        self._join_detection_pipeline_thread()
        self.worker_threads = []
        self._rebuild_frame_queue_from_control()
        self._spawn_worker_pool()

        # Start the feeder thread
        print("[INFO] Starting feeder thread (Mode: webcam)...")
        self._start_detection_pipeline_thread()
        self.feeder_thread = threading.Thread(target=self._feeder_loop, daemon=True)
        self.feeder_thread.start()

        # Start the display metronome
        self._start_metronome(self.fps, is_first_start=True)

    def process_screen(self):
        """Starts desktop screen capture as a live stream (same pipeline as webcam)."""
        self._wait_if_async_stop_pending()
        if self.processing:
            print("[WARN] Processing already active, cannot start screen capture.")
            return
        if self.file_type != "screen":
            print("[WARN] process_screen: Only applicable for screen input.")
            return
        if not mss_available():
            print("[ERROR] mss is not installed; cannot start screen capture.")
            video_control_actions.reset_media_buttons(self.main_window)
            return
        try:
            self.media_capture = create_screen_capture_from_control(
                self.main_window.control
            )
        except Exception as e:
            print(f"[ERROR] Failed to initialize screen capture: {e}")
            video_control_actions.reset_media_buttons(self.main_window)
            self.media_capture = None
            return

        ok, _probe = misc_helpers.read_frame(self.media_capture, 0)
        if not ok:
            print("[ERROR] Screen capture test read failed.")
            misc_helpers.release_capture(self.media_capture)
            self.media_capture = None
            video_control_actions.reset_media_buttons(self.main_window)
            return

        print("[INFO] Starting screen capture processing setup...")

        self.processing = True
        self.is_processing_segments = False
        self.recording = False
        graphics_view_actions.start_playback_fps_preview_session(self.main_window)
        self.sync_feeder_ui_face_flags_from_main_window()
        self.clear_recognition_embedding_cache()

        self._clear_frames_to_display_and_profiles()
        self.webcam_frames_to_display.queue.clear()
        self._clear_frame_and_raw_queues()

        # Same as process_webcam: sequential detection uses current_frame_number; reset so
        # interval/ByteTrack logic matches each live session (fixes screen swap after video).
        self.current_frame_number = 0
        self.last_detected_faces.clear()
        self._smoothed_kps.clear()

        fps = float(self.media_capture.get(cv2.CAP_PROP_FPS) or 0)
        if fps <= 0:
            fps = 30.0
        self.fps = fps
        print(f"[INFO] Screen capture target FPS: {self.fps}")

        self.join_and_clear_threads()
        self._join_detection_pipeline_thread()
        self.worker_threads = []
        self._rebuild_frame_queue_from_control()
        self._spawn_worker_pool()

        print("[INFO] Starting feeder thread (Mode: screen)...")
        self._start_detection_pipeline_thread()
        self.feeder_thread = threading.Thread(target=self._feeder_loop, daemon=True)
        self.feeder_thread.start()

        self._start_metronome(self.fps, is_first_start=True)
