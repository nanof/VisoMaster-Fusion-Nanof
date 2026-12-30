import threading
import weakref
import os
import subprocess as sp
import gc
import traceback
import json
import re
import sys
import tempfile
import time
from contextlib import contextmanager
from typing import Any, Dict, TYPE_CHECKING, Optional, Tuple
from PIL import Image
from packaging import version
import numpy as np
import onnxruntime
import torch
import onnx
from torchvision.transforms import v2

from app.processors.utils import faceutil
from app.processors.utils import cuda_sync
from app.processors.ort_io_dtype_utils import (
    SessionIoDtypeCache,
    _numpy_scalar_type_to_torch_dtype,
    _ort_warmup_numpy_dtype_for_input,
    normalize_ort_bind_device_type,
    resolve_session_io_dtype_maps,
)
from app.processors.ort_arena_shrink import OrtArenaShrink
from app.processors.trt_dynamic_batch_profiles import (
    merge_tensorrt_dynamic_shape_profiles,
)

# --- Optional Imports & Fallbacks ---

# KORNIA IMPORT
try:
    import kornia.color as K
except ImportError:
    K = None  # Fallback if Kornia is not installed
    print(
        "[WARN] Kornia library not found. Color space conversions will use power-law approximation."
    )

from PySide6 import QtCore

# TENSORRT IMPORT
try:
    import tensorrt as trt

    TENSORRT_AVAILABLE = True
except ModuleNotFoundError:
    print("[WARN] No TensorRT Found")
    TENSORRT_AVAILABLE = False
    trt = None

# --- Internal Project Imports ---

from app.processors.face_detectors import FaceDetectors
from app.processors.face_landmark_detectors import FaceLandmarkDetectors
from app.processors.face_masks import FaceMasks
from app.processors.face_mattings import FaceMattings
from app.processors.face_attributes import FaceAttributes
from app.processors.face_restorers import FaceRestorers
from app.processors.face_detailer import FaceDetailer
from app.processors.face_swappers import FaceSwappers
from app.processors.frame_enhancers import FrameEnhancers
from app.processors.face_editors import FaceEditors
from app.processors.face_reaging import FaceReaging
from app.processors.perform_recast import PerformRecast
from app.processors.step_times import (
    model_must_be_alone,
    model_run,
    model_starts,
    step_times,
    timed,
)
from app.processors.utils.dfm_model import DFMModel
from app.helpers.build_progress import BuildTimeStore, StageTracker
from app.processors.models_data import (
    models_dir,
    models_list,
    models_trt_list,
    arcface_mapping_model_dict,
    compound_models_mapping,
    fp16_safe_models_list,
    dynamic_batch_onnx_models,
    tensorrt_shape_infer_models,
)
from app.helpers.miscellaneous import is_file_exists, clear_static_grid_cache
from app.helpers.downloader import download_file
from app.processors.utils.ref_ldm_kv_embedding import KVExtractor

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow

# --- Global Configuration ---

onnxruntime.set_default_logger_severity(4)
onnxruntime.log_verbosity_level = -1

SRGB_GAMMA = (
    2.2  # More precise sRGB gamma handling is complex, this is an approximation
)


# --- Isolated Process Workers ---
# These functions run in a separate process to prevent fatal C++/CUDA
# crashes (like segmentation faults) from killing the main application.
def _probe_onnx_model_worker(
    model_path, providers_list, trt_options, session_options_dict
):
    """
    Worker function to be run in an isolated process to "warm up"
    an ONNX model, especially for the TensorRT provider.
    This triggers the engine cache build without freezing the main thread.
    """
    # Move all imports to top of function so sys.exit(1) is always available
    import os
    import sys
    import traceback
    import onnxruntime
    import torch

    try:
        # Create the SessionOptions object *inside* the worker process.
        session_options = onnxruntime.SessionOptions()
        if session_options_dict:
            for key, value in session_options_dict.items():
                # Use setattr to configure the SessionOptions object
                setattr(session_options, key, value)

        # Reconstruct the providers tuple
        providers = []
        for p in providers_list:
            if p == "TensorrtExecutionProvider":
                # This worker *must* have trt_options to trigger the build
                providers.append((p, trt_options))
            else:
                providers.append(p)

        print(f"[ONNX Prober]: Attempting to load {os.path.basename(model_path)}...")
        # This line is the one that triggers the build/cache generation
        session = onnxruntime.InferenceSession(
            model_path, sess_options=session_options, providers=providers
        )

        # Force this prober process to wait until all CUDA operations
        # (i.e., the engine build and serialization to disk)
        # are *fully* complete before this process exits.
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        # If we get here, the load and the synchronization worked.
        del session
        print("[ONNX Prober]: Load successful. TRT engine cache built and flushed.")
        sys.exit(0)  # Success
    except Exception:
        print("[ONNX Prober]: ERROR during model load probe.")
        traceback.print_exc()
        sys.exit(1)  # Failure


def gamma_encode_linear_rgb_to_srgb(linear_rgb: torch.Tensor, gamma=SRGB_GAMMA):
    """Converts linear RGB to sRGB. Uses Kornia if available for better accuracy."""
    if K is not None:
        # Kornia expects input in range [0, 1] and handles tensor dimensions correctly.
        return K.linear_rgb_to_srgb(linear_rgb.clamp(0.0, 1.0))
    else:
        # Fallback to the original power-law approximation
        return torch.pow(linear_rgb.clamp(0.0, 1.0), 1.0 / gamma)


def gamma_decode_srgb_to_linear_rgb(srgb: torch.Tensor, gamma=SRGB_GAMMA):
    """Converts sRGB to linear RGB. Uses Kornia if available for better accuracy."""
    if K is not None:
        # Kornia expects input in range [0, 1]
        return K.srgb_to_linear_rgb(srgb.clamp(0.0, 1.0))
    else:
        # Fallback to the original power-law approximation
        return torch.pow(srgb.clamp(0.0, 1.0), gamma)


# TensorRT EP needs static shapes on subgraph inputs; some ONNX exports omit them
# (ORT CUDA still runs them). See ORT: shape inference for TensorRT subgraphs.
# SPAN ×4: grafo dinámico + PixelShuffle; TensorRT EP (p. ej. FP16) suele dar salida corrupta con IOBinding.
# RealEsrx4v3 (realesr-general-x4v3): con TensorRT EP + teselas + buffer de salida reutilizado suele
# producir mosaicos/trozos desordenados; CUDA EP es estable (mismo patrón que SPAN).
# RIFE: the TensorRT EP builds and runs but returns wrong frames, in fp32 and fp16 alike
# (measured against known in-between frames: 13-20 dB, no better than a plain blend; CUDA EP 33-41 dB).
# GPEN-BFR-* / GFPGAN-*: ORT TensorRT EP has been observed to hang or crash the process
# on some Windows stacks (especially large GFPGAN-1024 engine builds). CUDA EP / GFPGANTorch
# are stable for these restorers.
# PerformRecast (all four sub-networks) run on the CUDA EP. W/G are required to: the warping
# module's 5-D GridSample and the SPADE generator are poorly supported by the TensorRT EP —
# for certain head poses TRT produces a corrupt (black) crop while CUDA EP is stable, and they
# run fp32 anyway so TRT brings little benefit. F/M are kept on CUDA EP too so the whole Recast
# pipeline uses one consistent, stable EP. NOTE: the CUDA EP allocates a per-thread execution
# context, and the video pipeline spawns fresh worker / single-frame threads on every play and
# slider reprocess — so PerformRecast funnels every inference through one dedicated thread (see
# PerformRecast._run / _get_ort_executor) to stop ORT accumulating GBs of per-thread contexts.
ONNX_MODELS_SKIP_TENSORRT_EP = frozenset(
    {
        "RvmPortraitMatting",
        "SPANx4Nomo",
        "SPANFx4Mssim",
        "RealEsrx4v3",
        "RifePreviewInterp",
        "RifePreviewInterpAlt",
        "GFPGANv1.4",
        "GFPGAN1024",
        "GPENBFR256",
        "GPENBFR256FP16",
        "GPENBFR512",
        "GPENBFR1024",
        "GPENBFR2048",
        "PerformRecastAppearanceFeatureExtractor",
        "PerformRecastMotionExtractor",
        "PerformRecastWarpingModule",
        "PerformRecastSpadeGenerator",
        # Tiny attribute net; TRT first-build cost dwarfs inference savings.
        "GenderAge",
    }
)

# Models that must run on the CPU EP even under a GPU provider.
#
# GenderAge (InsightFace buffalo genderage.onnx) is a 96x96 MobileNet whose
# depthwise convolutions make the CUDA EP log "OP Conv(...) running in Fallback
# mode. May be extremely slow." for *every* Conv, on *every* inference. Measured
# on an RTX 5070 Ti: ~233 ms per call on the CUDA EP versus ~0.6 ms on the CPU EP
# for the same batch of 3 faces (~400x). Neither cudnn_conv_use_max_workspace nor
# a fixed batch shape avoids the fallback, so the CPU EP is simply the fast path
# for this graph.
ONNX_MODELS_FORCE_CPU_EP = frozenset({"GenderAge"})

# Keep the tiny CPU-EP nets from grabbing every core away from the video pipeline.
CPU_EP_MODEL_INTRA_OP_THREADS = 2


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _providers_without_tensorrt_execution_provider(providers_for_model):
    """Drop TensorrtExecutionProvider entries for ORT fallback (CUDA EP still fast on Windows)."""
    out = []
    for p in providers_for_model:
        name = p[0] if isinstance(p, (tuple, list)) else p
        if name == "TensorrtExecutionProvider":
            continue
        out.append(p)
    if not out:
        return [("CUDAExecutionProvider"), ("CPUExecutionProvider")]
    return out


def _providers_with_trt_options(providers_for_model, trt_opts: dict):
    """Use per-model TensorRT EP options (FP16 whitelist, dynamic profiles) in ORT sessions."""
    out = []
    for p in providers_for_model:
        name = p[0] if isinstance(p, (tuple, list)) else p
        if name == "TensorrtExecutionProvider":
            out.append(("TensorrtExecutionProvider", dict(trt_opts)))
        else:
            out.append(p)
    return out


def _cuda_ep_memory_options() -> dict:
    """CUDA EP options that prevent unbounded per-inference VRAM growth.

    Root cause (observed with GPENBFR512 and other TensorRT-EP-incompatible models
    that fall back to the CUDA EP): ONNX Runtime's CUDA EP defaults to
    ``cudnn_conv_algo_search=EXHAUSTIVE`` and ``arena_extend_strategy=kNextPowerOfTwo``.
    EXHAUSTIVE re-benchmarks convolutions and allocates large workspace that is not
    reused across runs (the output tensor address changes every call), so the BFC
    arena grows ~1GB on every inference until the device OOMs. Only destroying the
    session ("Clear VRAM") reclaims it.

    Prefer ``HEURISTIC`` over ``DEFAULT`` for ``cudnn_conv_algo_search``: on RTX 50xx
    + ORT CUDA EP, ``DEFAULT`` puts ConvNeXt / MobileNet-style graphs (notably
    ``FaceLandmark203`` / ``FaceLandmark106``) into cuDNN *Fallback* mode
    (~150× slower: ~5 ms → ~750–800 ms). ``HEURISTIC`` keeps the fast cuDNN path
    without EXHAUSTIVE's workspace growth. Override via env for experimentation.
    """
    return {
        "arena_extend_strategy": os.environ.get(
            "VISIOMASTER_CUDA_ARENA_STRATEGY", "kSameAsRequested"
        ).strip()
        or "kSameAsRequested",
        "cudnn_conv_algo_search": os.environ.get(
            "VISIOMASTER_CUDNN_CONV_ALGO_SEARCH", "HEURISTIC"
        ).strip()
        or "HEURISTIC",
        "cudnn_conv_use_max_workspace": os.environ.get(
            "VISIOMASTER_CUDNN_CONV_MAX_WORKSPACE", "0"
        ).strip()
        or "0",
    }


def _patch_providers_cuda_device_id(providers_for_model, cuda_phys: int):
    """Ensure CUDAExecutionProvider uses the same ordinal as IOBinding / TensorRT EP.

    Also injects memory-bounding CUDA EP options (see ``_cuda_ep_memory_options``)
    so CUDA-EP sessions do not leak VRAM on every inference.
    """
    out = []
    cid = int(cuda_phys)
    mem_opts = _cuda_ep_memory_options()
    for p in providers_for_model:
        name = p[0] if isinstance(p, (tuple, list)) else p
        if name == "CUDAExecutionProvider":
            if isinstance(p, (tuple, list)) and len(p) >= 2 and isinstance(p[1], dict):
                opts = dict(p[1])
            else:
                opts = {}
            for _k, _v in mem_opts.items():
                opts.setdefault(_k, _v)
            opts["device_id"] = cid
            out.append(("CUDAExecutionProvider", opts))
        else:
            out.append(p)
    return out


def _ort_error_indicates_trt_engine_deserialize_failure(exc: BaseException) -> bool:
    """True when ORT failed loading a serialized TensorRT engine (stale/copied/wrong GPU cache)."""
    s = str(exc).lower()
    return "deserialize" in s and ("engine" in s or "tensorrt" in s)


def _extract_tensorrt_engine_path_from_ort_error(exc: BaseException) -> Optional[str]:
    """Parse ``*.engine`` path from ONNXRuntimeError text (Windows paths)."""
    s = str(exc)
    m = re.search(
        r"(?:from cache|deserialize engine from cache)\s*:\s*(.+?\.engine)",
        s,
        flags=re.I | re.DOTALL,
    )
    if m:
        candidate = (
            m.group(1).strip().rstrip(")").rstrip(";").strip().strip('"').strip("'")
        )
        if os.path.isfile(candidate):
            return candidate
    for m in re.finditer(r"([A-Za-z]:[^\r\n\"]+\.engine)", s):
        p = m.group(1).strip()
        if os.path.isfile(p):
            return p
    return None


# TensorRT EP + trt_dump_ep_context_model: paths under trt_ep_context_file_path must be
# non-empty relative segments (ORT rejects trt_engine_cache_path == "").
_TRT_REL_ENGINE_CACHE_DIR = "engines"
_TRT_REL_TIMING_CACHE_FILE = "trt_timing.cache"


class _TrtBuildCancelled(RuntimeError):
    """The user cancelled an in-progress TensorRT engine build."""


def _detection_name(_processor, _img, detect_mode="RetinaFace", *_, **__) -> str:
    return f"Face Detection ({detect_mode})"


class ModelsProcessor(QtCore.QObject):
    """
    Central hub for managing AI models (ONNX, TensorRT, PyTorch).
    Handles:
    - Model Loading/Unloading (Thread-safe)
    - TensorRT Engine compilation and caching
    - Inference wrapper methods for various tasks (detection, swapping, restoration)
    - GPU memory management
    """

    processing_complete = QtCore.Signal()
    model_loaded = QtCore.Signal()  # Signal emitted with Onnx InferenceSession

    # Signal to request the GUI thread to show the build dialog
    # Arguments: (str: window_title, str: label_text)
    show_build_dialog = QtCore.Signal(str, str)
    # Signal to request the GUI thread to hide the build dialog
    hide_build_dialog = QtCore.Signal()
    # Rich engine-build dialog: title, model label, expected seconds, build number.
    build_dialog_show = QtCore.Signal(str, str, float, int)
    build_dialog_log = QtCore.Signal(str)
    build_dialog_stage = QtCore.Signal(str)
    build_dialog_hide = QtCore.Signal()

    def __init__(self, main_window: "MainWindow", device="cuda"):
        """
        Initialises the ModelsProcessor.

        Sets up all model dictionaries, TensorRT options, provider lists, sub-processors
        (face detectors, masks, restorers, etc.), and helper state (locks, sync vectors).

        Args:
            main_window: The application's MainWindow, used to access UI controls and signals.
            device: Torch/ONNX device string — ``"cuda"`` or ``"cpu"``.
        """
        super().__init__()
        self.main_window = main_window
        self.K = K  # Assign the module-level K to an instance attribute
        self.provider_name = "TensorRT"
        # NOTE: internal_deep_copied_kv_map / internal_kv_map_source_filename were
        # placeholder attributes for a planned per-session KV-map cache.  They are
        # currently unused (never written after __init__).  If a future feature
        # populates them, ensure a matching cleanup path is added to the force-unload
        # path (delete_models_dfm / force_unload path) so the tensors are freed.
        self.internal_deep_copied_kv_map: Dict[str, Dict[str, torch.Tensor]] | None = (
            None
        )
        self.internal_kv_map_source_filename: str | None = None
        self.kv_extractor: Optional[KVExtractor] = None
        self.kv_extraction_lock = threading.Lock()
        self.gpu_index = 0
        self._thread_gpu_context = threading.local()
        self.device = device
        self.model_lock = threading.RLock()  # Reentrant lock for model access

        self.cuda_graph_capture_lock = threading.Lock()
        # MP-CUDA-02: Serialize ORT GPU inference across threads. Concurrent TRT/CUDA EP
        # runs (e.g. RIFE preview + face landmarks on different threads) can trigger
        # CUDA error 906 (legacy stream sync vs. peer graph capture).
        self.ort_cuda_inference_lock = threading.Lock()
        self._ort_cuda_device_locks: dict[int, threading.Lock] = {}
        self._ort_cuda_device_locks_mutex = threading.Lock()
        self._ort_arena_shrink = OrtArenaShrink()
        # TensorRT engine-build dialog. Created lazily on the GUI thread.
        self._trt_build_dialog = None
        self._build_cancel_event = threading.Event()
        # Models whose build was cancelled: frames do not start it again by themselves.
        self._cancelled_builds: set[str] = set()
        self._probe_pumping = False
        self._trt_build_session_count = 0
        self._build_time_store = BuildTimeStore(
            os.path.join(str(models_dir), "trt_build_times.json")
        )
        self.build_dialog_show.connect(self._on_build_dialog_show)
        self.build_dialog_log.connect(self._on_build_dialog_log)
        self.build_dialog_stage.connect(self._on_build_dialog_stage)
        self.build_dialog_hide.connect(self._on_build_dialog_hide)
        # Optional: one lock per InferenceSession when VISIOMASTER_ORT_PER_SESSION_LOCK=1
        # (experimental — may improve overlap across workers; test for CUDA instability).
        self._ort_session_inference_locks: "weakref.WeakKeyDictionary" = (
            weakref.WeakKeyDictionary()
        )
        self._ort_session_inference_locks_mutex = threading.Lock()
        self._ort_per_session_lock_warned = False
        # MP-PIPELINE-METRICS: lock wait vs held under run_session_with_iobinding
        self._ort_metrics_lock = threading.Lock()
        self._ort_lock_wait_s_accum = 0.0
        self._ort_lock_held_s_accum = 0.0
        self._ort_inference_calls = 0
        self._triton_dialog_hooks_registered = False
        self._compile_callbacks_registered = False

        # VRAM diagnostics (opt-in via VISIOMASTER_VRAM_TRACE=1). Counts how many
        # times a *new* ONNX/TRT session was actually built/loaded (cache misses),
        # so a caller can tell apart one-time working-set growth from per-action
        # reload churn.
        self._real_model_loads = 0
        self._vram_trace_enabled = os.environ.get(
            "VISIOMASTER_VRAM_TRACE", ""
        ).strip().lower() in ("1", "true", "yes", "on")

        # Keep Triton and torch.compile callback setup off the default startup path.
        # Both are registered lazily when the Custom provider is selected.

        # --- TENSORRT WORKSPACE ---
        MIN_WORKSPACE_SIZE = 1073741824  # 1 GB
        FALLBACK_WORKSPACE_SIZE = 4294967296  # 4 GB

        workspace_size = FALLBACK_WORKSPACE_SIZE

        try:
            # Total VRAM for TRT workspace: use a valid physical ordinal (emulation may use logical > 0).
            _phys = 0
            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                _ng = int(torch.cuda.device_count())
                _phys = max(0, min(int(self.gpu_index), _ng - 1))
                total_vram = torch.cuda.get_device_properties(_phys).total_memory

                # Safely allocate 40% of total VRAM for TensorRT workspace
                calculated_workspace = int(total_vram * 0.40)

                # Enforce a minimum of 1 GB to avoid compilation failures on very low-end GPUs
                workspace_size = max(calculated_workspace, MIN_WORKSPACE_SIZE)
        except Exception as e:
            print(f"[WARN] Failed to retrieve CUDA properties: {e}")
            workspace_size = FALLBACK_WORKSPACE_SIZE

        # Default TensorRT options
        self.trt_ep_options = {
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": "tensorrt-engines",
            "trt_timing_cache_enable": True,
            "trt_timing_cache_path": "tensorrt-engines",
            "trt_dump_ep_context_model": True,
            "trt_ep_context_file_path": "tensorrt-engines",
            "trt_layer_norm_fp32_fallback": True,
            "trt_max_workspace_size": workspace_size,
            "trt_builder_optimization_level": 5,
        }
        # A set to keep track of models that have been loaded but
        # have not had their engine built (lazy build).
        self.models_pending_build: set = set()
        self.providers = []
        self._refresh_trt_options_for_gpu()
        self.providers = self._build_providers_for_name(self.provider_name)
        self._sync_torch_cuda_device()
        if self.device == "cuda" and torch.cuda.is_available():
            try:
                names = [
                    torch.cuda.get_device_name(i)
                    for i in range(int(torch.cuda.device_count()))
                ]
                listed = ", ".join(f"{i}: {n}" for i, n in enumerate(names))
                print(f"[INFO] CUDA devices: {listed}", flush=True)
            except Exception:
                pass
        self.syncvec = torch.empty((1, 1), dtype=torch.float32, device=self.device)
        self.nThreads = 1

        # Initialize models and models_path dictionaries
        self.models: Dict[str, onnxruntime.InferenceSession] = {}
        # ONNX session I/O element types (name -> numpy scalar type) for IOBinding.
        # Used for FP16 graphs without changing float32 defaults. Invalidated by session
        # identity, not by unload_model (see get_ort_session_io_numpy_dtype_maps).
        self._ort_session_io_dtype_cache: SessionIoDtypeCache = {}
        self.models_path = {}
        self.models_data = {}

        for model_data in models_list:
            model_name, model_path = model_data["model_name"], model_data["local_path"]
            self.models[model_name] = None  # Model Instance placeholder
            self.models_path[model_name] = model_path
            self.models_data[model_name] = {
                "local_path": model_data["local_path"],
                "hash": model_data["hash"],
                "url": model_data.get("url"),
            }

        self.dfm_models: Dict[str, DFMModel] = {}
        self.dfm_inference_lock = threading.Lock()
        self.force_unload_in_progress = False
        self._model_last_used_mono: Dict[str, float] = {}
        # Catalog name -> monotonic deadline; soft-retired until then (or VRAM flush).
        self._model_pending_unload_mono: Dict[str, float] = {}
        self.models_trt: Dict[str, Any] = {}

        # Initialize Sub-Processors
        self.face_detectors = FaceDetectors(self)
        self.face_landmark_detectors = FaceLandmarkDetectors(self)
        self.face_masks = FaceMasks(self)
        self.face_mattings = FaceMattings(self)
        self.face_attributes = FaceAttributes(self)
        self.face_restorers = FaceRestorers(self)
        self.face_detailer = FaceDetailer(self)
        self.face_swappers = FaceSwappers(self)
        self.frame_enhancers = FrameEnhancers(self)
        self.face_editors = FaceEditors(self)
        self.face_reaging = FaceReaging(self)
        self.perform_recast = PerformRecast(self)
        # Optional MuseTalk lip-sync (pytorch_extras). Created lazily; never loaded at init.
        self.musetalk_engine = None
        # Last-stage FlashVSR / SeedVR2 upscaler. Created lazily; never loaded at init.
        self.pipeline_upscaler_engine = None

        # Initialize Mask Latent
        self.lp_mask_crop_latent = faceutil.create_faded_inner_mask(
            size=(64, 64),
            border_thickness=3,
            fade_thickness=8,
            blur_radius=3,
            device=self.device,
        )
        self.lp_mask_crop_latent = torch.unsqueeze(
            self.lp_mask_crop_latent, 0
        )  # Shape: [1, 64, 64]

        # Denoiser specific initializations (VR180 feature compatible)
        num_ddpm_timesteps = 1000
        linear_start_val = 0.0015
        linear_end_val = 0.0155
        self.betas_np = ModelsProcessor.make_beta_schedule(
            schedule="linear",
            n_timestep=num_ddpm_timesteps,
            linear_start=linear_start_val,
            linear_end=linear_end_val,
        )
        self.alphas_np = 1.0 - self.betas_np
        self.alphas_cumprod_np = np.cumprod(self.alphas_np, axis=0)
        self.alphas_cumprod_torch = (
            torch.from_numpy(self.alphas_cumprod_np).float().to(self.device)
        )
        # NOTE: vae_scale_factor=1.0 is intentional for this model's specific VAE configuration
        self.vae_scale_factor = 1.0

        # Cache for DDIM schedule tensors, keyed by (ddim_steps, ddim_eta).
        # Bounded LRU: each entry holds ~4 GPU tensors; at most 20 unique step/eta
        # combos are expected in practice (steps 1–100, eta 0.0 or 1.0).
        from collections import OrderedDict as _OD

        self._ddim_schedule_cache: _OD = _OD()
        self._DDIM_CACHE_MAX = 20
        self._ddim_cache_lock = threading.Lock()

        self.clip_session: list = []

        # --- Face Analysis Constants (ArcFace/Landmarks) ---
        self.arcface_dst = np.array(
            [
                [38.2946, 51.6963],
                [73.5318, 51.5014],
                [56.0252, 71.7366],
                [41.5493, 92.3655],
                [70.7299, 92.2041],
            ],
            dtype=np.float32,
        )
        self.FFHQ_kps = np.array(
            [
                [192.98138, 239.94708],
                [318.90277, 240.1936],
                [256.63416, 314.01935],
                [201.26117, 371.41043],
                [313.08905, 371.15118],
            ]
        )
        self.mean_lmk: list = []
        self.anchors: list = []
        self.emap: list = []
        self.LandmarksSubsetIdxs = [
            0,
            1,
            4,
            5,
            6,
            7,
            8,
            10,
            13,
            14,
            17,
            21,
            33,
            37,
            39,
            40,
            46,
            52,
            53,
            54,
            55,
            58,
            61,
            63,
            65,
            66,
            67,
            70,
            78,
            80,
            81,
            82,
            84,
            87,
            88,
            91,
            93,
            95,
            103,
            105,
            107,
            109,
            127,
            132,
            133,
            136,
            144,
            145,
            146,
            148,
            149,
            150,
            152,
            153,
            154,
            155,
            157,
            158,
            159,
            160,
            161,
            162,
            163,
            168,
            172,
            173,
            176,
            178,
            181,
            185,
            191,
            195,
            197,
            234,
            246,
            249,
            251,
            263,
            267,
            269,
            270,
            276,
            282,
            283,
            284,
            285,
            288,
            291,
            293,
            295,
            296,
            297,
            300,
            308,
            310,
            311,
            312,
            314,
            317,
            318,
            321,
            323,
            324,
            332,
            334,
            336,
            338,
            356,
            361,
            362,
            365,
            373,
            374,
            375,
            377,
            378,
            379,
            380,
            381,
            382,
            384,
            385,
            386,
            387,
            388,
            389,
            390,
            397,
            398,
            400,
            402,
            405,
            409,
            415,
            454,
            466,
            468,
            469,
            470,
            471,
            472,
            473,
            474,
            475,
            476,
            477,
        ]

        self.normalize = v2.Normalize(
            mean=[0.0, 0.0, 0.0], std=[1 / 1.0, 1 / 1.0, 1 / 1.0]
        )

        self.lp_mask_crop = self.face_editors.lp_mask_crop
        self.lp_lip_array = self.face_editors.lp_lip_array
        self.rgb_to_linear_rgb_converter = None
        self.linear_rgb_to_rgb_converter = None

    def _ensure_dynamic_batch_onnx(self, model_name: str, onnx_path: str) -> str:
        """Return a copy of the ONNX that accepts any batch size.

        Only for the models in ``dynamic_batch_onnx_models``. The copy is cached next
        to the original as ``*.batch.onnx`` and reused unless the source is newer.
        """
        if model_name not in dynamic_batch_onnx_models:
            return onnx_path

        sidecar_path = onnx_path[: -len(".onnx")] + ".batch.onnx"
        tmp_path = f"{sidecar_path}.{os.getpid()}.tmp"
        try:
            if os.path.exists(sidecar_path) and (
                os.path.getmtime(sidecar_path) >= os.path.getmtime(onnx_path)
            ):
                return sidecar_path

            model = onnx.load(onnx_path)
            for value in [*model.graph.input, *model.graph.output]:
                value.type.tensor_type.shape.dim[0].dim_param = "batch"
            # The stored intermediate shapes still say batch 1.
            del model.graph.value_info[:]
            onnx.save(model, tmp_path)
            os.replace(tmp_path, sidecar_path)
            return sidecar_path
        except Exception as e:
            print(
                f"[WARN] Could not prepare the batched ONNX for {model_name} ({e}). "
                "Using the original, one face at a time."
            )
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            return onnx_path

    def _ensure_trt_ready_onnx(self, model_name: str, onnx_path: str) -> str:
        """Return an ONNX path that the TensorRT EP can build an engine from.

        Some models (see ``tensorrt_shape_infer_models``) contain ops — notably
        5-D ``GridSample`` in the PerformRecast warping module — whose output
        tensors carry no static shape. The TensorRT EP refuses such graphs with
        "has no shape specified. Please run shape inference on the onnx model
        first." We fix this once by pinning the batch dimension to 1 (the app
        always feeds a single face) and running ONNX Runtime's symbolic shape
        inference, then caching the result next to the original as
        ``*.trtshape.onnx``. The cached file is reused unless the source ONNX is
        newer. For models not in the list, the original path is returned as-is.
        """
        if model_name not in tensorrt_shape_infer_models:
            return onnx_path
        if not onnx_path.lower().endswith(".onnx"):
            return onnx_path

        sidecar_path = onnx_path[: -len(".onnx")] + ".trtshape.onnx"
        try:
            if os.path.exists(sidecar_path) and (
                os.path.getmtime(sidecar_path) >= os.path.getmtime(onnx_path)
            ):
                return sidecar_path

            print(
                f"[INFO] Preparing TensorRT-ready (shape-inferred) ONNX for {model_name}..."
            )
            # Shape inference can take several seconds on large graphs (e.g. the
            # ~200 MB PerformRecast warping module). Surface a dialog so the UI
            # does not appear frozen during this one-time preprocessing step.
            self.show_build_dialog.emit(
                "Preparing TensorRT Model",
                f"Running shape inference for:\n{model_name}\n\n"
                f"This one-time step prepares the model for the TensorRT engine "
                f"build and may take a moment.",
            )
            try:
                from onnxruntime.tools.onnx_model_utils import make_dim_param_fixed
                from onnxruntime.tools.symbolic_shape_infer import (
                    SymbolicShapeInference,
                )

                model = onnx.load(onnx_path)
                # Pin the dynamic 'batch' axis to 1 so symbolic dims (e.g.
                # "50*batch") resolve to concrete values the TensorRT builder
                # accepts.
                try:
                    make_dim_param_fixed(model.graph, "batch", 1)
                except Exception as dim_err:
                    # Not fatal — symbolic shape inference may still add shapes.
                    print(f"[WARN] Could not pin batch dim for {model_name}: {dim_err}")
                model = SymbolicShapeInference.infer_shapes(
                    model, auto_merge=True, guess_output_rank=True
                )
                onnx.save(model, sidecar_path)
                del model
                gc.collect()
            finally:
                self.hide_build_dialog.emit()
            print(f"[INFO] Wrote shape-inferred ONNX: {os.path.basename(sidecar_path)}")
            return sidecar_path
        except Exception as e:
            print(
                f"[WARN] Shape-inference preprocessing failed for {model_name} ({e}). "
                f"Falling back to the original ONNX."
            )
            traceback.print_exc()
            return onnx_path

    # --- TensorRT build progress dialog ---
    # Slots stay on this QObject so a worker-thread emit is queued onto the
    # GUI thread that owns ModelsProcessor.

    def present_simple_build_dialog(self, title: str, text: str) -> None:
        """Show the build dialog for a step that cannot be cancelled."""
        self._on_build_dialog_show(title, text, -1.0, 0)

    @QtCore.Slot(str, str, float, int)
    def _on_build_dialog_show(
        self, title: str, model_label: str, expected_seconds: float, build_number: int
    ) -> None:
        if self._trt_build_dialog is None:
            from app.ui.widgets.trt_build_dialog import TrtBuildDialog

            self._trt_build_dialog = TrtBuildDialog(self.main_window)
            self._trt_build_dialog.cancel_requested.connect(
                self._build_cancel_event.set
            )
        self._build_cancel_event.clear()
        self._trt_build_dialog.start_build(
            title, model_label, expected_seconds, build_number
        )

    @QtCore.Slot(str)
    def _on_build_dialog_log(self, line: str) -> None:
        if self._trt_build_dialog is not None:
            self._trt_build_dialog.append_log_line(line)

    @QtCore.Slot(str)
    def _on_build_dialog_stage(self, stage_label: str) -> None:
        if self._trt_build_dialog is not None:
            self._trt_build_dialog.set_stage(stage_label)

    @QtCore.Slot()
    def _on_build_dialog_hide(self) -> None:
        if self._trt_build_dialog is not None:
            self._trt_build_dialog.finish()

    @staticmethod
    def _terminate_probe(probe_process) -> None:
        """Terminate a probe subprocess, escalating to kill() if needed."""
        probe_process.terminate()
        try:
            probe_process.wait(timeout=10)
        except sp.TimeoutExpired:
            probe_process.kill()
            try:
                probe_process.wait(timeout=10)
            except sp.TimeoutExpired:
                pass

    def _json_safe(self, value: Any) -> Any:
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        if isinstance(value, dict):
            return {str(key): self._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._json_safe(item) for item in value]
        return str(value)

    def _run_build_probe(
        self,
        onnx_path: str,
        providers_list: list,
        trt_options: Dict[str, Any],
        session_options_dict: Dict[str, Any],
        model_name: str,
        timeout_seconds: int = 900,
    ) -> int:
        """Run ``_probe_onnx_model_worker`` in a subprocess with a stdout pipe.

        Returns the probe exit code (0 = cache built). Log lines are printed
        and forwarded to the progress dialog. Cancel and the timeout both
        stop the process.
        """
        config = {
            "model_path": onnx_path,
            "providers": self._json_safe(providers_list),
            "trt_options": self._json_safe(trt_options),
            "session_options": self._json_safe(session_options_dict),
        }
        config_path = None
        probe_process = None
        self._probe_pumping = True
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".json",
                prefix="vm_probe_",
                delete=False,
                encoding="utf-8",
            ) as handle:
                json.dump(config, handle)
                config_path = handle.name

            runner_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "trt_probe_launch.py"
            )
            repo_root = os.path.abspath(
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
            )
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            pythonpath = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                repo_root + (os.pathsep + pythonpath if pythonpath else "")
            )
            probe_process = sp.Popen(
                [sys.executable, "-u", runner_path, config_path],
                stdout=sp.PIPE,
                stderr=sp.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=repo_root,
                env=env,
            )
            stage_tracker = StageTracker()

            def _pump_output() -> None:
                assert probe_process.stdout is not None
                for line in probe_process.stdout:
                    stripped = line.rstrip("\r\n")
                    print(stripped, flush=True)
                    self.build_dialog_log.emit(stripped)
                    new_stage = stage_tracker.update(stripped)
                    if new_stage is not None:
                        self.build_dialog_stage.emit(new_stage)

            reader = threading.Thread(target=_pump_output, daemon=True)
            reader.start()

            deadline = time.monotonic() + timeout_seconds
            app = QtCore.QCoreApplication.instance()
            on_gui_thread = (
                app is not None and QtCore.QThread.currentThread() == app.thread()
            )
            while probe_process.poll() is None:
                if self._build_cancel_event.is_set():
                    print(f"[INFO] Engine build for {model_name} cancelled by user.")
                    self._terminate_probe(probe_process)
                    self._clean_tensorrt_cache(onnx_path, trt_options)
                    raise _TrtBuildCancelled(
                        "TensorRT engine build cancelled by user."
                    )
                if time.monotonic() > deadline:
                    print(
                        f"[ERROR] Probe process for {model_name} timed out! Terminating."
                    )
                    self._terminate_probe(probe_process)
                    print(
                        f"[INFO] Cleaning up TensorRT cache for {model_name} "
                        "after timeout..."
                    )
                    self._clean_tensorrt_cache(onnx_path, trt_options)
                    raise RuntimeError("TensorRT Engine build timed out.")
                if on_gui_thread:
                    QtCore.QCoreApplication.processEvents()
                time.sleep(0.1)

            reader.join(timeout=5)
            if self._build_cancel_event.is_set():
                print(f"[INFO] Engine build for {model_name} cancelled by user.")
                self._clean_tensorrt_cache(onnx_path, trt_options)
                raise _TrtBuildCancelled("TensorRT engine build cancelled by user.")
            return (
                probe_process.returncode if probe_process.returncode is not None else 1
            )
        finally:
            self._probe_pumping = False
            if probe_process is not None and probe_process.poll() is None:
                self._terminate_probe(probe_process)
            if config_path:
                try:
                    os.remove(config_path)
                except OSError:
                    pass

    def _clean_tensorrt_cache(self, onnx_path: str, trt_options: Dict[str, Any]) -> None:
        """Delete a partial engine cache for one model so a retry can rebuild it."""
        context_dir = trt_options.get("trt_ep_context_file_path") or trt_options.get(
            "trt_engine_cache_path", "tensorrt-engines"
        )
        context_dir = os.path.abspath(str(context_dir))
        engine_dir_opt = str(
            trt_options.get("trt_engine_cache_path") or _TRT_REL_ENGINE_CACHE_DIR
        )
        if os.path.isabs(engine_dir_opt):
            search_dirs = [context_dir, engine_dir_opt]
        else:
            search_dirs = [context_dir, os.path.join(context_dir, engine_dir_opt)]
        search_dirs = list(dict.fromkeys(search_dirs))

        prefixes: list[str] = []
        explicit_prefix = trt_options.get("trt_engine_cache_prefix")
        if explicit_prefix:
            prefixes.append(str(explicit_prefix))
        base_onnx_name = os.path.splitext(os.path.basename(onnx_path))[0]
        if base_onnx_name:
            prefixes.append(base_onnx_name)
        prefixes = list(dict.fromkeys(prefixes))
        if not prefixes:
            return

        engine_paths: list[str] = []
        for directory in search_dirs:
            for prefix in prefixes:
                ctx_file_path = os.path.join(directory, f"{prefix}_ctx.onnx")
                if os.path.isfile(ctx_file_path):
                    try:
                        with open(ctx_file_path, "rb") as handle:
                            content = handle.read()
                        match = re.search(rb"[A-Za-z0-9_.-]+\.engine", content)
                        if match:
                            engine_name = match.group(0).decode("utf-8")
                            for folder in search_dirs:
                                engine_paths.append(os.path.join(folder, engine_name))
                    except OSError as exc:
                        print(
                            f"[WARN] Could not read context file {ctx_file_path}: {exc}"
                        )
                    try:
                        os.remove(ctx_file_path)
                        print(f"[INFO] Deleted TensorRT context file: {ctx_file_path}")
                    except OSError as exc:
                        print(f"[WARN] Failed to delete {ctx_file_path}: {exc}")
            if not os.path.isdir(directory):
                continue
            try:
                names = os.listdir(directory)
            except OSError as exc:
                print(f"[WARN] Failed to list {directory}: {exc}")
                continue
            for file_name in names:
                if not any(file_name.startswith(prefix) for prefix in prefixes):
                    continue
                if file_name.endswith((".engine", ".profile", ".timing", ".cache")):
                    engine_paths.append(os.path.join(directory, file_name))

        for engine_path in dict.fromkeys(engine_paths):
            if os.path.isfile(engine_path):
                try:
                    os.remove(engine_path)
                    print(f"[INFO] Deleted TensorRT cache file: {engine_path}")
                except OSError as exc:
                    print(f"[WARN] Failed to delete {engine_path}: {exc}")

    def _check_tensorrt_cache(
        self,
        model_name: str,
        onnx_path: str,
        *,
        cache_root: Optional[str] = None,
    ) -> bool:
        """
        Checks if a valid TensorRT cache (ctx and engine file) exists for the given model.
        Returns True if a valid cache is found, False otherwise.

        When *cache_root* is set (multi-GPU load on a specific CUDA ordinal), only that
        directory is checked — no legacy flat ``tensorrt-engines/`` fallback.

        Accepts both legacy ORT-named engines (``TensorrtExecutionProvider_*.engine``)
        and explicit-prefixed engines (e.g. ``ModelName_*.engine``), and looks for
        ctx files under either the UI model name or the ONNX basename.
        """
        try:
            base_onnx_name = os.path.splitext(os.path.basename(onnx_path))[0]
            possible_prefixes = list(
                dict.fromkeys([p for p in (model_name, base_onnx_name) if p])
            )

            if cache_root is not None:
                cache_candidates = [cache_root]
            else:
                # Per-GPU cache root (matches _refresh_trt_options_for_gpu).
                cache_dir = self._tensorrt_gpu_cache_root()
                cache_candidates = [cache_dir]
                # Legacy layout before per-GPU dirs: ctx under tensorrt-engines/
                # Only reuse it when Primary GPU is CUDA device 0. Otherwise we would
                # load GPU-0 TensorRT engines while ``device_id`` targets another GPU,
                # which keeps VRAM/compute on GPU 0 (common report with TensorRT-Engine).
                legacy_root = os.path.abspath("tensorrt-engines")
                primary_phys = self._primary_cuda_device_ordinal()
                if (
                    primary_phys == 0
                    and os.path.abspath(cache_dir) != legacy_root
                    and os.path.isdir(legacy_root)
                ):
                    cache_candidates.append(legacy_root)

            for cache_dir in cache_candidates:
                for prefix in possible_prefixes:
                    ctx_file_name = f"{prefix}_ctx.onnx"
                    ctx_file_path = os.path.join(cache_dir, ctx_file_name)
                    if not (
                        os.path.exists(ctx_file_path) and os.path.isfile(ctx_file_path)
                    ):
                        continue

                    with open(ctx_file_path, "rb") as f:
                        content = f.read()

                    # Legacy ORT naming or explicit-prefixed engines.
                    match = re.search(rb"[A-Za-z0-9_.-]+\.engine", content)
                    if not match:
                        continue

                    engine_name = match.group(0).decode("utf-8")
                    # Engines under ctx dir / engines / (relative trt_engine_cache_path).
                    engine_file_path = os.path.join(
                        cache_dir, _TRT_REL_ENGINE_CACHE_DIR, engine_name
                    )
                    if os.path.exists(engine_file_path):
                        return True
                    # Flat next to _ctx.onnx (legacy or brief empty-string experiment).
                    flat = os.path.join(cache_dir, engine_name)
                    if os.path.exists(flat):
                        return True
                    # Older ORT layout: tensorrt-engines/tensorrt-engines/<engine>
                    nested = os.path.join(
                        cache_dir, os.path.basename(cache_dir), engine_name
                    )
                    if os.path.exists(nested):
                        return True

            return False

        except Exception as e:
            print(f"[ERROR] Failed TensorRT cache check: {e}")
            return False

    def _schedule_ort_warmup_if_enabled(self, model_name: str, session) -> None:
        if not bool(self.main_window.control.get("ModelWarmupOnLoadToggle", False)):
            return
        if session is None:
            return
        QtCore.QTimer.singleShot(
            0,
            lambda mn=model_name, s=session: self._try_ort_session_warmup(mn, s),
        )

    def _try_ort_session_warmup(self, model_name: str, session) -> None:
        try:
            feeds: Dict[str, np.ndarray] = {}
            for inp in session.get_inputs():
                shape = []
                for d in inp.shape:
                    if isinstance(d, int) and d > 0:
                        shape.append(d)
                    else:
                        return
                dt = _ort_warmup_numpy_dtype_for_input(inp)
                feeds[inp.name] = np.zeros(shape, dtype=dt)
            session.run(None, feeds)
        except Exception as e:
            print(
                f"[WARN] ORT warmup skipped for {model_name}: {e}",
                flush=True,
            )

    def _model_unload_grace_seconds(self) -> float:
        """Seconds to keep a soft-retired ONNX session before unload (0 = immediate)."""
        try:
            return float(
                self.main_window.control.get("ModelUnloadGraceSecondsSlider", 60) or 0
            )
        except (TypeError, ValueError):
            return 60.0

    def _cancel_pending_unload_locked(self, model_name: str) -> None:
        """Drop pending unload entries for *model_name* and multi-GPU variants (lock held)."""
        if not model_name:
            return
        prefix = f"{model_name}__cuda"
        for key in list(self._model_pending_unload_mono.keys()):
            if key == model_name or key.startswith(prefix):
                self._model_pending_unload_mono.pop(key, None)

    def touch_model_usage(self, model_name: str) -> None:
        """Mark *model_name* as recently used and cancel any scheduled unload."""
        if not model_name:
            return
        now = time.monotonic()
        storage_key = self._ort_session_storage_key(model_name)
        with self.model_lock:
            self._model_last_used_mono[storage_key] = now
            if storage_key != model_name:
                self._model_last_used_mono[model_name] = now
            self._cancel_pending_unload_locked(model_name)
            if storage_key != model_name:
                self._cancel_pending_unload_locked(storage_key)

    def process_pending_model_unloads(self, *, force_all: bool = False) -> None:
        """Unload soft-retired models whose grace deadline has passed (or all if *force_all*)."""
        if self.main_window.control.get("KeepModelsAliveToggle", False):
            if not self.force_unload_in_progress:
                return
        now = time.monotonic()
        with self.model_lock:
            due = [
                name
                for name, deadline in list(self._model_pending_unload_mono.items())
                if force_all or now >= deadline
            ]
            for name in due:
                self._model_pending_unload_mono.pop(name, None)
        for name in due:
            self.unload_model(name, force_immediate=True)

    def flush_pending_model_unloads(self) -> None:
        """Immediately unload every soft-retired model (e.g. Clear GPU / low VRAM)."""
        self.process_pending_model_unloads(force_all=True)

    def _vram_headroom_low(self) -> bool:
        """True when free device memory is scarce enough to reclaim soft-retired sessions."""
        if self.device == "cpu" or not torch.cuda.is_available():
            return False
        try:
            free_b, total_b = torch.cuda.mem_get_info(
                self._logical_to_physical_cuda_index(self.clamp_gpu_index(self.gpu_index))
            )
            if total_b <= 0:
                return False
            # Reclaim when less than ~15% free or under ~1.5 GiB free.
            return (free_b / total_b) < 0.15 or free_b < int(1.5 * (1024**3))
        except Exception:
            return False

    def _selected_swapper_models(self) -> set[str]:
        """Model names of the swappers chosen in the interface or for any face."""
        window = self.main_window
        names: set[str] = set()
        for params in (window.current_widget_parameters, *window.parameters.values()):
            names.add(str(params.get("SwapModelSelection", "")))
            if params.get("SecondarySwapperEnableToggle", False):
                names.add(str(params.get("SecondarySwapModelSelection", "")))
        if "SimSwap512-CrossFace" in names:
            names |= {"SimSwap512", "CrossFaceSimSwap"}
        # Shown as "HyperSwap-v1" and "GhostFace-v1", loaded as "HyperSwapv1"...
        return {re.sub(r"-(v\d)$", r"\1", name) for name in names if name}

    def evict_idle_onnx_models(self) -> None:
        """Process grace-period retires, then idle TTL eviction (ModelEvictIdleMinutesSlider)."""
        self.process_pending_model_unloads()
        try:
            mins = int(
                self.main_window.control.get("ModelEvictIdleMinutesSlider", 0) or 0
            )
        except (TypeError, ValueError):
            mins = 0
        if mins <= 0:
            return
        if self.main_window.control.get("KeepModelsAliveToggle", False):
            return
        if getattr(self.main_window.video_processor, "processing", False):
            return
        max_age = float(mins) * 60.0
        now = time.monotonic()
        protect = self._selected_swapper_models()
        to_drop: list[str] = []
        with self.model_lock:
            for name, inst in list(self.models.items()):
                if inst is None:
                    continue
                if name.split("__cuda")[0] in protect:
                    continue
                if name in self._model_pending_unload_mono:
                    continue  # grace path owns this name
                last = self._model_last_used_mono.get(name, now)
                if now - last > max_age:
                    to_drop.append(name)
        for name in to_drop:
            self.unload_model(name, force_immediate=True)

    def _providers_for_onnx_model(self, model_name: str):
        """ORT provider list for one ONNX file (CUDA fallback when TRT cannot init)."""
        if model_name in ONNX_MODELS_FORCE_CPU_EP:
            return [("CPUExecutionProvider")]
        if model_name not in ONNX_MODELS_SKIP_TENSORRT_EP:
            return self.providers
        uses_trt = any(
            (p[0] if isinstance(p, tuple) else p) == "TensorrtExecutionProvider"
            for p in self.providers
        )
        if not uses_trt:
            return self.providers
        if self.device == "cpu":
            return [("CPUExecutionProvider")]
        return [("CUDAExecutionProvider"), ("CPUExecutionProvider")]

    def device_used_gb(self) -> float:
        """Total VRAM in use on the current CUDA device (GB), across ALL libraries.

        Uses ``torch.cuda.mem_get_info`` (free/total of the physical device), so it
        captures ONNX Runtime / TensorRT / CUDA-EP allocations that live OUTSIDE
        PyTorch's caching allocator — the memory ``torch.cuda.empty_cache()`` can
        never reclaim and that the VRAM monitor actually shows. Returns 0 on CPU.
        """
        if not torch.cuda.is_available():
            return 0.0
        try:
            free_b, total_b = torch.cuda.mem_get_info()
            return (total_b - free_b) / (1024.0**3)
        except Exception:
            return 0.0

    def vram_snapshot_gb(self) -> Tuple[float, float]:
        """Return ``(device_used_gb, torch_reserved_gb)`` for the current CUDA device.

        First element = real device usage (incl. ORT/TRT). Second = PyTorch's own
        caching-allocator reservation (usually tiny here, since inference runs on
        ORT/TRT sessions rather than torch tensors).
        """
        if not torch.cuda.is_available():
            return (0.0, 0.0)
        return (
            self.device_used_gb(),
            torch.cuda.memory_reserved() / (1024.0**3),
        )

    def vram_trace(self, tag: str) -> None:
        """Print a real-device VRAM snapshot when VISIOMASTER_VRAM_TRACE=1."""
        if not self._vram_trace_enabled or not torch.cuda.is_available():
            return
        device_used, torch_reserved = self.vram_snapshot_gb()
        print(
            f"[VRAM] {tag}: device_used={device_used:.2f}GB "
            f"torch_reserved={torch_reserved:.2f}GB real_loads={self._real_model_loads}",
            flush=True,
        )

    def forget_cancelled_builds(self) -> None:
        """The user asked for something new: cancelled builds may start again.

        Without ``model_lock``: a build holds it for minutes, and this runs on the UI
        thread, which must stay free for its Cancel button.
        """
        self._cancelled_builds.clear()

    def load_model(self, model_name, session_options=None):
        """
        Loads an AI model (ONNX) with thread safety.
        Handles checking for existing TensorRT caches and launching the build probe if needed.
        """
        if self._probe_pumping:
            print(
                "[INFO] Ignoring a model load while a TensorRT engine build is running.",
                flush=True,
            )
            return None
        storage_key_peek = self._ort_session_storage_key(model_name)
        # Only reclaim soft-retired sessions when VRAM headroom is low (keep grace otherwise).
        if (
            model_name != "DMDNetTorch"
            and not self.models.get(storage_key_peek)
            and self.models_trt.get(storage_key_peek) is None
            and self._model_pending_unload_mono
            and self._vram_headroom_low()
        ):
            print(
                "[INFO] Low VRAM headroom: flushing soft-retired ONNX models before load",
                flush=True,
            )
            self.flush_pending_model_unloads()

        if model_name in compound_models_mapping:
            compound_sessions = {}
            all_successful = True
            for sub_model_name in compound_models_mapping[model_name]:
                sub_session = self.load_model(
                    sub_model_name, session_options=session_options
                )
                if sub_session is None:
                    all_successful = False
                    print(
                        f"[WARN] Sub-model '{sub_model_name}' of compound "
                        f"'{model_name}' failed to load."
                    )
                compound_sessions[sub_model_name] = sub_session
            return compound_sessions if all_successful else None

        with self.model_lock:
            storage_key = self._ort_session_storage_key(model_name)
            if self.models.get(storage_key):
                self._model_last_used_mono[storage_key] = time.monotonic()
                self._cancel_pending_unload_locked(model_name)
                self._cancel_pending_unload_locked(storage_key)
                return self.models[storage_key]

            existing_trt = self.models_trt.get(storage_key)
            if existing_trt is not None:
                self._model_last_used_mono[storage_key] = time.monotonic()
                self._cancel_pending_unload_locked(model_name)
                self._cancel_pending_unload_locked(storage_key)
                return existing_trt

            if storage_key in self._cancelled_builds and self.provider_name in (
                "TensorRT",
                "TensorRT-Engine",
            ):
                return None

            if model_name == "DMDNetTorch":
                return self.face_restorers.ensure_dmdnet_loaded()

            model_instance = None
            onnx_path = self.models_path.get(model_name)
            if not onnx_path:
                print(
                    f"[ERROR] Model path for '{model_name}' not found in models_data."
                )
                return None
            if not str(onnx_path).lower().endswith(".onnx"):
                print(
                    f"[WARN] Skipping ORT load for non-ONNX asset '{model_name}'."
                )
                return None

            # Some models need a shape-inferred graph before the TensorRT EP can
            # build an engine. This transparently swaps in a cached sidecar so the
            # whole TRT chain (profiles, cache key, probe, session) stays
            # coherent; the original path is untouched for download/integrity
            # checks. No-op for every model not in tensorrt_shape_infer_models.
            onnx_path = self._ensure_trt_ready_onnx(model_name, onnx_path)
            onnx_path = self._ensure_dynamic_batch_onnx(model_name, onnx_path)

            session_phys = self._session_phys_for_ort_load()
            trt_cache_dir = self._tensorrt_cache_root_for_physical(session_phys)

            providers_for_model = self._providers_for_onnx_model(model_name)
            providers_for_model = _patch_providers_cuda_device_id(
                providers_for_model, session_phys
            )
            if model_name in ONNX_MODELS_FORCE_CPU_EP:
                if session_options is None:
                    session_options = onnxruntime.SessionOptions()
                    session_options.intra_op_num_threads = (
                        CPU_EP_MODEL_INTRA_OP_THREADS
                    )
                print(
                    f"[INFO] {model_name}: using CPU EP "
                    "(CUDA EP runs every Conv in cuDNN fallback mode, ~400x slower).",
                    flush=True,
                )
            elif (
                model_name in ONNX_MODELS_SKIP_TENSORRT_EP
                and providers_for_model is not self.providers
            ):
                print(
                    f"[INFO] {model_name}: using CUDA EP (TensorRT EP incompatible with this ONNX graph)."
                )

            # If TensorRT-Engine provider is selected, prioritize loading/building the TRT engine.
            if self.provider_name in ["TensorRT", "TensorRT-Engine"]:
                # Check if there is a corresponding TRT model definition
                trt_model_info = next(
                    (m for m in models_trt_list if m["model_name"] == model_name), None
                )
                if trt_model_info:
                    print(
                        f"[INFO] Provider is TensorRT-Engine, attempting to load TRT model for '{model_name}'..."
                    )
                    # This will build the engine if it doesn't exist.
                    _vram_before = self.device_used_gb()
                    model_instance = self.load_model_trt(model_name)
                    if model_instance:
                        old_trt = self.models_trt.get(storage_key)
                        if old_trt is not None and old_trt is not model_instance:
                            del old_trt
                        self.models_trt[storage_key] = model_instance
                        self._model_last_used_mono[storage_key] = time.monotonic()
                        self._cancel_pending_unload_locked(model_name)
                        self._cancel_pending_unload_locked(storage_key)
                        self._real_model_loads += 1
                        step_times.model_loaded()
                        if self._vram_trace_enabled:
                            _vram_after = self.device_used_gb()
                            print(
                                f"[VRAM] LOAD(trt) {model_name}: device_used "
                                f"{_vram_before:.2f} -> {_vram_after:.2f}GB "
                                f"(+{_vram_after - _vram_before:.2f}GB) "
                                f"real_loads={self._real_model_loads}",
                                flush=True,
                            )
                        self._schedule_ort_warmup_if_enabled(model_name, model_instance)
                        # No need to load ONNX version if TRT succeeds
                        return model_instance
                    else:
                        print(
                            f"[WARN] Failed to load/build TRT engine for '{model_name}'. Falling back to ONNX Runtime."
                        )

            build_was_triggered = (
                False  # MP-05: flag to track if build dialog was shown
            )
            trt_session_loading_dialog_shown = False

            # --- DYNAMIC PRECISION CONFIGURATION (WHITELIST FP16) ---
            model_trt_options = dict(self._trt_ep_options_for_physical(session_phys))

            # Check if the model is explicitly marked as safe for FP16 in models_data.py
            if model_name in fp16_safe_models_list:
                model_trt_options["trt_fp16_enable"] = True
                print(f"[INFO] FP16 Acceleration ENABLED for {model_name}")
            else:
                model_trt_options["trt_fp16_enable"] = False

            _trt_ctrl = (
                dict(getattr(self.main_window, "control", {}) or {})
                if getattr(self, "main_window", None) is not None
                else None
            )
            model_trt_options = merge_tensorrt_dynamic_shape_profiles(
                model_name, model_trt_options, onnx_path, control=_trt_ctrl
            )

            is_tensorrt_load = any(
                (p[0] if isinstance(p, tuple) else p) == "TensorrtExecutionProvider"
                for p in providers_for_model
            )

            if onnx_path.lower().endswith(".onnx"):
                # Only run the isolated probe if TensorRT is the target provider
                if is_tensorrt_load:
                    # Check if engine config file exists...
                    cache_is_valid = self._check_tensorrt_cache(
                        model_name, onnx_path, cache_root=trt_cache_dir
                    )
                    if os.environ.get(
                        "VISIOMASTER_LOG_TRT_CACHE", ""
                    ).strip().lower() in (
                        "1",
                        "true",
                        "yes",
                        "on",
                    ):
                        print(
                            f"[TRT-CACHE] model={model_name} onnx_cache_valid={cache_is_valid}",
                            flush=True,
                        )

                    # If no engine config file or cache file exists run the probe
                    if not cache_is_valid:
                        print(
                            f"[INFO] TensorRT load detected for {model_name}. Running isolated probe..."
                        )

                        try:
                            # The probe worker uses one thread while it builds the engine.
                            sess_options_dict = {"intra_op_num_threads": 1}
                            current_providers_list = [
                                p[0] if isinstance(p, tuple) else p
                                for p in providers_for_model
                            ]

                            self._trt_build_session_count += 1
                            expected_seconds = (
                                self._build_time_store.expected_seconds(model_name)
                                or -1.0
                            )
                            # The dialog also clears it, but maybe after the build starts.
                            self._build_cancel_event.clear()
                            self.build_dialog_show.emit(
                                "Building TensorRT Cache",
                                "Building TensorRT engine cache for:\n"
                                f"{os.path.basename(onnx_path)}",
                                float(expected_seconds),
                                self._trt_build_session_count,
                            )
                            build_was_triggered = True

                            probe_successful = False
                            last_exit_code = None
                            max_retries = 3

                            for attempt in range(max_retries):
                                print(
                                    f"[INFO] Probe attempt {attempt + 1} of {max_retries} for {model_name}..."
                                )
                                if attempt > 0:
                                    self.build_dialog_stage.emit(
                                        f"Retrying the build (attempt {attempt + 1} of {max_retries})..."
                                    )

                                exitcode = 1
                                build_started = time.monotonic()
                                try:
                                    exitcode = self._run_build_probe(
                                        onnx_path,
                                        current_providers_list,
                                        model_trt_options,
                                        sess_options_dict,
                                        model_name,
                                        timeout_seconds=900,
                                    )
                                except _TrtBuildCancelled:
                                    raise
                                except Exception as e:
                                    print(f"[ERROR] Process execution failed: {e}")
                                    exitcode = 1
                                last_exit_code = exitcode

                                if exitcode == 0:
                                    self._build_time_store.record(
                                        model_name, time.monotonic() - build_started
                                    )
                                    self.build_dialog_stage.emit(
                                        "Loading the built engine into the app..."
                                    )
                                    print(
                                        f"[INFO] Probe successful for {model_name}. Cache should be built."
                                    )
                                    probe_successful = True
                                    break
                                print(
                                    f"[WARN] Probe attempt {attempt + 1} failed with exit code {exitcode}."
                                )
                                self._clean_tensorrt_cache(onnx_path, model_trt_options)
                                if attempt < max_retries - 1:
                                    print("[INFO] Retrying in 2 seconds...")
                                    time.sleep(2.0)

                            if not probe_successful:
                                raise RuntimeError(
                                    f"[ERROR] ONNX/TensorRT probe process failed after {max_retries} attempts. Last exit code: {last_exit_code}"
                                )

                        except _TrtBuildCancelled:
                            if build_was_triggered:
                                self.hide_build_dialog.emit()
                            print(
                                f"[INFO] TensorRT engine build for {model_name} was "
                                "cancelled. Press Play or Record, or select the option "
                                "again, to build it."
                            )
                            self._cancelled_builds.add(storage_key)
                            self.models[storage_key] = None
                            return None
                        except Exception:
                            # MP-05: only emit hide_build_dialog when build was triggered
                            if build_was_triggered:
                                self.hide_build_dialog.emit()

                            print(f"[ERROR] Isolated probe failed for {model_name}.")
                            print(
                                "[ERROR] The model will not be loaded. This is likely a fatal TensorRT/CUDA error."
                            )
                            traceback.print_exc()
                            self.models[storage_key] = (
                                None  # Ensure it's marked as not loaded
                            )
                            return None  # Abort the load

            ort_providers = (
                _providers_with_trt_options(providers_for_model, model_trt_options)
                if is_tensorrt_load
                else providers_for_model
            )

            # Now, proceed with the *actual* load in the main thread.
            try:
                # MP-01: Double-checked load after re-acquiring the lock.
                # Another thread may have loaded this model while we were in the probe.
                if self.models.get(storage_key):
                    print(
                        f"[INFO] Skipped loading: {model_name} is already loaded in memory (post-probe check)."
                    )
                    return self.models.get(storage_key)

                if is_tensorrt_load and not build_was_triggered:
                    self.show_build_dialog.emit(
                        "Loading TensorRT Engine",
                        f"Loading TensorRT engine for:\n"
                        f"{os.path.basename(onnx_path)}\n\n"
                        f"This can take time on first run after startup.\n"
                        f"Please wait...",
                    )
                    trt_session_loading_dialog_shown = True
                    print(
                        f"[INFO] {model_name}: creating ONNX Runtime session with TensorRT EP...",
                        flush=True,
                    )

                def _create_ort_session(providers_list):
                    if session_options is None:
                        return onnxruntime.InferenceSession(
                            onnx_path,
                            providers=providers_list,
                        )
                    return onnxruntime.InferenceSession(
                        onnx_path,
                        sess_options=session_options,
                        providers=providers_list,
                    )

                try:
                    model_instance = _create_ort_session(ort_providers)
                    if is_tensorrt_load:
                        print(
                            f"[INFO] {model_name}: TensorRT ONNX Runtime session created.",
                            flush=True,
                        )
                except Exception as e_ort_first:
                    model_instance = None
                    e_fallback = e_ort_first
                    # Stale engines (e.g. copied from another GPU folder, incomplete write, TRT upgrade)
                    # deserialize badly — delete the cited file and retry TensorRT EP once before CUDA EP.
                    if (
                        is_tensorrt_load
                        and _ort_error_indicates_trt_engine_deserialize_failure(
                            e_ort_first
                        )
                    ):
                        bad_engine = _extract_tensorrt_engine_path_from_ort_error(
                            e_ort_first
                        )
                        if bad_engine:
                            try:
                                os.remove(bad_engine)
                                print(
                                    f"[INFO] {model_name}: removed unreadable TensorRT engine "
                                    f"(will rebuild). Cache file:\n  {bad_engine}",
                                    flush=True,
                                )
                                model_instance = _create_ort_session(ort_providers)
                                print(
                                    f"[INFO] {model_name}: TensorRT ONNX Runtime session created.",
                                    flush=True,
                                )
                            except OSError as rm_err:
                                print(
                                    f"[WARN] {model_name}: could not delete TRT cache "
                                    f"{bad_engine}: {rm_err}",
                                    flush=True,
                                )
                            except Exception as e_retry:
                                e_fallback = e_retry

                    if model_instance is None:
                        fb_providers = _patch_providers_cuda_device_id(
                            _providers_without_tensorrt_execution_provider(
                                providers_for_model
                            ),
                            session_phys,
                        )
                        if (
                            is_tensorrt_load
                            and self.device != "cpu"
                            and len(fb_providers) < len(providers_for_model)
                        ):
                            print(
                                f"[WARN] {model_name}: ONNX Runtime load failed with current "
                                f"providers ({e_fallback!s}); retrying without TensorrtExecutionProvider."
                            )
                            try:
                                model_instance = _create_ort_session(fb_providers)
                            except Exception:
                                print(
                                    f"[ERROR] {model_name}: CUDA/CPU fallback session also failed."
                                )
                                traceback.print_exc()
                                self.models[storage_key] = None
                                return None
                        else:
                            raise e_fallback

                # This ensures the CUDA context is synchronized after a new TRT
                # engine build, before we try to load it.
                if build_was_triggered:
                    if torch.cuda.is_available():
                        # Only synchronise current stream
                        torch.cuda.current_stream().synchronize()

                    # Check cache AGAIN.
                    # If the probe succeeded BUT the cache STILL doesn't exist,
                    # it's a "Lazy Build" model.
                    if not self._check_tensorrt_cache(
                        model_name, onnx_path, cache_root=trt_cache_dir
                    ):
                        print(
                            f"[INFO] Model {model_name} requires a lazy build (engine not found after probe)."
                        )
                        self.models_pending_build.add(storage_key)

                # New session replaces any cached ONNX I/O dtype map from a prior load.
                self._ort_session_io_dtype_cache.pop(model_name, None)
                self.models[storage_key] = model_instance
                print(
                    f"[INFO] Loading model: {model_name} with provider: {self.provider_name}"
                )
                if model_name == "Inswapper128":
                    graph = onnx.load(self.models_path[model_name]).graph
                    emap_initializer = None
                    for initializer in graph.initializer:
                        if initializer.name == "emap":
                            emap_initializer = initializer
                            break

                    if emap_initializer:
                        self.emap = onnx.numpy_helper.to_array(emap_initializer)
                    else:
                        self.emap = onnx.numpy_helper.to_array(graph.initializer[-1])
                    # MP-17: release large ONNX graph object after emap extraction
                    del graph
                    gc.collect()
                self._model_last_used_mono[storage_key] = time.monotonic()
                self._cancel_pending_unload_locked(model_name)
                self._cancel_pending_unload_locked(storage_key)
                self._real_model_loads += 1
                step_times.model_loaded()
                self.vram_trace(f"LOAD(onnx) {model_name}")
                self._schedule_ort_warmup_if_enabled(model_name, model_instance)
                return model_instance

            except Exception:
                # This catch is still valuable for non-fatal errors
                print(f"[ERROR] Failed to load model {model_name} (even after probe).")
                traceback.print_exc()
                if model_instance is not None:
                    del model_instance
                    gc.collect()
                self.models[storage_key] = None
                return None

            finally:
                # MP-05: Hide only if we showed build/loading dialog in this load path.
                if build_was_triggered or trt_session_loading_dialog_shown:
                    self.hide_build_dialog.emit()

    def check_and_clear_pending_build(self, model_name: str) -> bool:
        """
        Checks if a model is pending its first-run lazy build.
        If it is, it clears the flag and returns True.
        """
        sk = self._ort_session_storage_key(model_name)
        with self.model_lock:
            if sk in self.models_pending_build:
                print(
                    f"[INFO] Model '{model_name}' is triggering its first-run lazy build."
                )
                # MP-08: use discard for atomic, safe removal (no KeyError)
                self.models_pending_build.discard(sk)
                return True
        return False

    def load_dfm_model(self, dfm_model):
        """Loads a DeepFaceLab model instance."""
        with self.model_lock:
            if self.dfm_models.get(dfm_model):
                return self.dfm_models[dfm_model]

            self.main_window.model_loading_signal.emit()
            try:
                max_models_to_keep = self.main_window.control["MaxDFMModelsSlider"]
                total_loaded_models = len(self.dfm_models)
                # Ensure max_models_to_keep > 0 to avoid evicting when set to 0 (unlimited)
                if total_loaded_models >= max_models_to_keep and max_models_to_keep > 0:
                    print("[INFO] Clearing DFM Model (max capacity reached)")
                    model_name, model_instance = list(self.dfm_models.items())[0]
                    del model_instance
                    self.dfm_models.pop(model_name)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                # --- Isolate TensorRT cache and bypass DFM internal garbage names ---
                import copy
                import re
                import os

                dfm_providers = copy.deepcopy(self.providers)

                if (
                    dfm_providers
                    and isinstance(dfm_providers[0], tuple)
                    and dfm_providers[0][0] == "TensorrtExecutionProvider"
                ):
                    trt_options = dict(dfm_providers[0][1])

                    # 1. Clean the filename to create a safe string
                    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "", dfm_model)
                    if safe_name.lower().endswith(".dfm"):
                        safe_name = safe_name[:-4]

                    # 2. Use absolute paths for the dedicated cache directory to avoid OS pathing bugs
                    cache_base = os.path.abspath("tensorrt-engines")
                    dedicated_cache_dir = os.path.join(
                        cache_base, "dfm_caches", safe_name
                    )
                    os.makedirs(dedicated_cache_dir, exist_ok=True)

                    # 3. Route cache paths
                    trt_options["trt_engine_cache_path"] = dedicated_cache_dir
                    trt_options["trt_timing_cache_path"] = os.path.join(
                        dedicated_cache_dir, "timing.cache"
                    )

                    # 4. Override the internal ONNX model name.
                    trt_options["trt_engine_cache_prefix"] = safe_name

                    # 5. Disable Context dumping for DFM.
                    trt_options["trt_dump_ep_context_model"] = False
                    if "trt_ep_context_file_path" in trt_options:
                        del trt_options["trt_ep_context_file_path"]

                    dfm_providers[0] = ("TensorrtExecutionProvider", trt_options)

                self.dfm_models[dfm_model] = DFMModel(
                    self.main_window.dfm_model_manager.get_models_data()[dfm_model],
                    dfm_providers,
                    self.device,
                    ort_cuda_run_lock=self.ort_cuda_inference_lock,
                    ort_run_with_iobinding=self.run_session_with_iobinding,
                )
            except Exception:
                print(f"[ERROR] Failed to load DFM model {dfm_model}.")
                traceback.print_exc()
                self.dfm_models[dfm_model] = None
            finally:
                step_times.model_loaded()
                self.main_window.model_loaded_signal.emit()

            return self.dfm_models.get(dfm_model)

    def delete_models(self):
        """Unloads all ONNX models."""
        model_names_to_unload = list(self.models.keys())
        for model_name in model_names_to_unload:
            self.unload_model(model_name)
        self.clip_session = []

    def delete_models_dfm(self):
        """Unloads all DFM models."""
        model_names_to_unload = list(self.dfm_models.keys())
        for model_name in model_names_to_unload:
            self.unload_dfm_model(model_name)

    def unload_dfm_model(self, model_name_to_unload):
        """
        Unloads a single DFM model instance from memory.

        Respects the KeepModelsAliveToggle control unless a force-unload is in progress.
        Frees the Python object, runs gc.collect(), and clears the CUDA cache.
        """
        # Check if unloading should be skipped
        if not self.force_unload_in_progress:
            if self.main_window.control.get("KeepModelsAliveToggle", False):
                return  # Skip unloading
        with self.model_lock:
            if (
                model_name_to_unload
                and model_name_to_unload in self.dfm_models
                and self.dfm_models.get(model_name_to_unload) is not None
            ):
                print(f"[INFO] Unloading DFM model: {model_name_to_unload}")
                model_instance = self.dfm_models.pop(model_name_to_unload, None)
                if model_instance:
                    del model_instance
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def unload_model(self, model_name_to_unload, force_immediate: bool = False):
        """
        Unloads a single ONNX model from memory.

        By default schedules a grace-period unload (``ModelUnloadGraceSecondsSlider``)
        so rapid model switches do not thrash VRAM. Pass ``force_immediate=True`` or
        set ``force_unload_in_progress`` (Clear GPU / provider switch) for a hard unload.

        Handles the ``self.models`` (ONNX) dictionary. Respects the KeepModelsAliveToggle
        control unless a force-unload is in progress. Frees the Python object, runs
        gc.collect(), and clears the CUDA cache when something was actually unloaded.
        """
        # Check if unloading should be skipped
        if not self.force_unload_in_progress:
            if self.main_window.control.get("KeepModelsAliveToggle", False):
                return  # Skip unloading

        if model_name_to_unload in compound_models_mapping:
            for sub_name in compound_models_mapping[model_name_to_unload]:
                self.unload_model(sub_name, force_immediate=force_immediate)
            return

        grace = self._model_unload_grace_seconds()
        immediate = (
            bool(force_immediate)
            or self.force_unload_in_progress
            or grace <= 0.0
        )
        if not immediate:
            if not model_name_to_unload:
                return
            due = time.monotonic() + grace
            with self.model_lock:
                self._model_pending_unload_mono[model_name_to_unload] = due
            print(
                f"[INFO] Scheduled unload of {model_name_to_unload} "
                f"in {grace:.0f}s (grace period)",
                flush=True,
            )
            return

        with self.model_lock:
            unloaded = False
            self._cancel_pending_unload_locked(model_name_to_unload)

            if model_name_to_unload == "DMDNetTorch":
                self.face_restorers.unload_dmdnet()
                return

            # Handle ONNX models (for CUDA, CPU, and TensorRT providers).
            # Multi-GPU uses keys like ``ArcFace__cuda1`` in addition to the catalog name.
            if model_name_to_unload:
                keys_to_drop = [
                    k
                    for k in list(self.models.keys())
                    if k == model_name_to_unload
                    or k.startswith(f"{model_name_to_unload}__cuda")
                ]
                for k in keys_to_drop:
                    model_instance = self.models.get(k)
                    if model_instance is not None:
                        print(f"[INFO] Unloading ONNX model: {k}")
                        self._model_last_used_mono.pop(k, None)
                        # The I/O dtype map is left in place on purpose: callers that
                        # still hold this session need it to finish binding. It is
                        # invalidated by session identity, not by unload.
                        self.models[k] = None
                        del model_instance
                        unloaded = True
                    elif k in self.models:
                        self.models[k] = None
                for sk in list(self.models_pending_build):
                    if sk == model_name_to_unload or sk.startswith(
                        f"{model_name_to_unload}__cuda"
                    ):
                        self.models_pending_build.discard(sk)
                trt_keys = [
                    k
                    for k in list(getattr(self, "models_trt", {}).keys())
                    if k == model_name_to_unload
                    or k.startswith(f"{model_name_to_unload}__cuda")
                ]
                for k in trt_keys:
                    inst = self.models_trt.pop(k, None)
                    if inst is not None:
                        del inst
                        unloaded = True

            if unloaded:
                _vram_before_unload = self.device_used_gb()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if self._vram_trace_enabled and torch.cuda.is_available():
                    _vram_after_unload = self.device_used_gb()
                    print(
                        f"[VRAM] UNLOAD {model_name_to_unload}: device_used "
                        f"{_vram_before_unload:.2f} -> {_vram_after_unload:.2f}GB "
                        f"({_vram_after_unload - _vram_before_unload:+.2f}GB)",
                        flush=True,
                    )

    def get_ort_session_io_numpy_dtype_maps(
        self, model_name: str, session: Any = None
    ) -> Tuple[Dict[str, type], Dict[str, type]]:
        """Return ``(input_name -> np scalar type, output_name -> np scalar type)`` from the ONNX graph.

        Types follow ORT ``NodeArg.type`` strings (e.g. ``tensor(float16)``). Prefer passing
        the InferenceSession the caller already holds so binding survives ``unload_model``
        races (see ``resolve_session_io_dtype_maps``).
        """
        with self.model_lock:
            return resolve_session_io_dtype_maps(
                self._ort_session_io_dtype_cache,
                model_name,
                session
                if session is not None
                else self.models.get(self._ort_session_storage_key(model_name)),
            )

    def get_ort_io_numpy_dtype(
        self,
        model_name: str,
        tensor_name: str,
        *,
        is_output: bool,
        session: Any = None,
    ) -> type:
        """Declared numpy scalar type for one ONNX input or output (defaults to float32)."""
        ins, outs = self.get_ort_session_io_numpy_dtype_maps(
            model_name, session=session
        )
        table = outs if is_output else ins
        return table.get(tensor_name, np.float32)

    def get_ort_io_torch_dtype(
        self,
        model_name: str,
        tensor_name: str,
        *,
        is_output: bool,
        session: Any = None,
    ) -> torch.dtype:
        """``torch.dtype`` matching the ONNX-declared type for I/O binding / buffers."""
        return _numpy_scalar_type_to_torch_dtype(
            self.get_ort_io_numpy_dtype(
                model_name, tensor_name, is_output=is_output, session=session
            )
        )

    def bind_ort_io_input(
        self,
        io_binding: Any,
        model_name: str,
        input_name: str,
        tensor: torch.Tensor,
        *,
        device_type: Optional[str] = None,
        device_id: Optional[int] = None,
        session: Any = None,
    ) -> torch.Tensor:
        """Cast ``tensor`` to ONNX-declared input dtype; ``bind_input`` with matching ``element_type``."""
        t = tensor.to(
            dtype=self.get_ort_io_torch_dtype(
                model_name, input_name, is_output=False, session=session
            )
        ).contiguous()
        exp_np = self.get_ort_io_numpy_dtype(
            model_name, input_name, is_output=False, session=session
        )
        dev_t = normalize_ort_bind_device_type(
            device_type if device_type is not None else self.get_ort_bind_device_type()
        )
        cuda_id = (
            int(device_id)
            if device_id is not None
            else self.get_ort_bind_input_cuda_device_id()
        )
        io_binding.bind_input(
            name=input_name,
            device_type=dev_t,
            device_id=cuda_id,
            element_type=np.dtype(exp_np),
            shape=t.size(),
            buffer_ptr=t.data_ptr(),
        )
        return t

    def bind_ort_io_output(
        self,
        io_binding: Any,
        model_name: str,
        output_name: str,
        tensor: torch.Tensor,
        *,
        device_type: Optional[str] = None,
        device_id: Optional[int] = None,
        session: Any = None,
    ) -> None:
        """Bind a preallocated device tensor as an ONNX output; dtype must match the graph."""
        exp_td = self.get_ort_io_torch_dtype(
            model_name, output_name, is_output=True, session=session
        )
        if tensor.dtype != exp_td:
            raise TypeError(
                f"{model_name}: output buffer {output_name!r} has dtype {tensor.dtype} but "
                f"ONNX declares {exp_td}; allocate torch.empty(..., dtype={exp_td})."
            )
        t = tensor.contiguous()
        exp_np = self.get_ort_io_numpy_dtype(
            model_name, output_name, is_output=True, session=session
        )
        dev_t = normalize_ort_bind_device_type(
            device_type if device_type is not None else self.get_ort_bind_device_type()
        )
        cuda_id = (
            int(device_id)
            if device_id is not None
            else self.get_ort_bind_input_cuda_device_id()
        )
        io_binding.bind_output(
            name=output_name,
            device_type=dev_t,
            device_id=cuda_id,
            element_type=np.dtype(exp_np),
            shape=t.size(),
            buffer_ptr=t.data_ptr(),
        )

    def bind_ort_output_dynamic(self, io_binding: Any, output_name: str) -> None:
        """Bind an output for ORT-managed allocation on the **active** CUDA device.

        ``IoBinding.bind_output(name, device_type)`` defaults ``device_id`` to **0**,
        which breaks when Primary GPU is not 0 (allocator / CUDNN errors).
        """
        dt = self.get_ort_bind_device_type()
        if dt == "cuda":
            io_binding.bind_output(
                output_name,
                dt,
                int(self.get_ort_bind_input_cuda_device_id()),
            )
        else:
            io_binding.bind_output(output_name, dt)

    def run_onnx_io_binding(
        self,
        model_name: str,
        inputs: Dict[str, torch.Tensor],
        output_spec: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Run ORT with I/O binding; dtypes follow the loaded ONNX graph (see ``bind_ort_io_input``)."""
        session = self.models.get(self._ort_session_storage_key(model_name))
        if session is None:
            raise RuntimeError(f"Model {model_name} not loaded")
        io_binding = session.io_binding()
        self.get_ort_session_io_numpy_dtype_maps(model_name, session=session)

        for name, tensor in list(inputs.items()):
            inputs[name] = self.bind_ort_io_input(
                io_binding, model_name, name, tensor, session=session
            )

        for name, tensor in output_spec.items():
            self.bind_ort_io_output(
                io_binding, model_name, name, tensor, session=session
            )

        is_lazy_build = self.check_and_clear_pending_build(model_name)
        if is_lazy_build:
            self.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
            )

        try:
            if self.uses_cuda_ep_for_thread():
                cuda_sync.blocking_stream_sync()
            elif self.device != "cpu":
                self.syncvec.cpu()

            self.run_session_with_iobinding(session, io_binding)
        finally:
            if is_lazy_build:
                self.hide_build_dialog.emit()

        return output_spec

    def showModelLoadingProgressBar(self):
        """Shows the model-loading progress dialog in the UI."""
        self.main_window.model_load_dialog.show()

    def hideModelLoadProgressBar(self):
        """Closes the model-loading progress dialog if it is open."""
        if self.main_window.model_load_dialog:
            self.main_window.model_load_dialog.close()

    def warm_up_custom_kernels(self):
        """Optional manual warm-up: pre-build CUDA graph runners for the
        currently-active models to eliminate first-frame lag."""
        if self.provider_name != "Custom":
            return

        print("[CustomProvider] Pre-building CUDA graph runners for active models...")
        self.face_detectors._get_det10g_runner()
        self.face_detectors._get_yolo_runner()
        self.face_masks._get_faceparser_runner()
        self.face_masks._get_xseg_runner()
        self.face_masks._get_occluder_runner()
        self.face_masks._get_vgg_combo_runner()
        self.face_swappers._get_w600k_runner()
        self.face_swappers._get_inswapper_runner_b1()
        self.face_landmark_detectors._get_landmark203_runner()
        self.face_landmark_detectors._get_fan2dfan4_runner()
        self.face_landmark_detectors._get_landmark5_runner()
        self.face_landmark_detectors._get_1k3d68_runner()
        self.face_landmark_detectors._get_det106_runner()
        self.face_landmark_detectors._get_peppapig98_runner()
        self.face_landmark_detectors._get_landmark478_runner()
        self.face_landmark_detectors._get_blendshapes_runner()
        self.face_restorers._get_restoreformer_runner()
        self.face_restorers._get_ref_ldm_encoder_runner()
        self.face_restorers._get_ref_ldm_decoder_runner()
        # UNet CUDA graph requires a kv_map_template (from a reference image) so
        # the graph cannot be captured here.  Pre-load the model weights only so
        # the first-frame weight-load latency is eliminated.
        self.face_restorers._get_ref_ldm_unet_torch()
        for _gpen_size in (256, 512, 1024, 2048):
            self.face_restorers._get_gpen_runner(_gpen_size, "std")
        self.face_restorers._get_gpen_runner(256, "fp16hf")
        print("[CustomProvider] Pre-build complete.")

    def _ensure_triton_build_dialog_registered(self):
        if self._triton_dialog_hooks_registered:
            return
        try:
            from custom_kernels.triton_ops import register_triton_build_dialog

            register_triton_build_dialog(
                lambda title, msg: self.show_build_dialog.emit(title, msg),
                lambda: self.hide_build_dialog.emit(),
            )
            self._triton_dialog_hooks_registered = True
        except Exception:
            pass  # Triton not installed or import failed — no dialog, no crash

    def _ensure_compile_callbacks_registered(self):
        if self._compile_callbacks_registered:
            return
        try:
            from custom_kernels.compile_utils import register_compile_callbacks
            from PySide6.QtCore import QCoreApplication, QEventLoop

            register_compile_callbacks(
                poll_fn=lambda: QCoreApplication.processEvents(
                    QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
                ),
                show_fn=lambda title, msg: self.show_build_dialog.emit(title, msg),
                hide_fn=lambda: self.hide_build_dialog.emit(),
            )
            self._compile_callbacks_registered = True
        except Exception:
            pass  # compile_utils not available or Qt import failed

    def _primary_cuda_device_ordinal(self) -> int:
        """CUDA ordinal for **Primary GPU** in Settings (ignores worker thread routing).

        Used for global TRT option refresh and UI-driven loads. FrameWorker threads
        that route to another physical GPU use :meth:`_session_phys_for_ort_load`
        so ORT sessions, caches, and IOBinding agree on the same CUDA ordinal.
        """
        return self._logical_to_physical_cuda_index(
            self.clamp_gpu_index(self.gpu_index)
        )

    def _tensorrt_cache_root_for_physical(self, phys_ord: int) -> str:
        """``tensorrt-engines/gpu{N}`` for a concrete CUDA device ordinal (multi-GPU ORT)."""
        try:
            n = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        except Exception:
            n = 0
        if n > 0:
            gpu_idx = max(0, min(int(phys_ord), n - 1))
        else:
            gpu_idx = int(phys_ord)
        return os.path.abspath(os.path.join("tensorrt-engines", f"gpu{gpu_idx}"))

    def _tensorrt_gpu_cache_root(self) -> str:
        """Absolute TRT EP context + engines directory for the primary CUDA device."""
        logical_pri = self.clamp_gpu_index(self.gpu_index)
        phys = self._logical_to_physical_cuda_index(logical_pri)
        try:
            n = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        except Exception:
            n = 0
        gpu_idx = phys if n > 0 else logical_pri
        return self._tensorrt_cache_root_for_physical(gpu_idx)

    def _refresh_trt_options_for_gpu(self) -> None:
        # ORT TensorRT EP + trt_dump_ep_context_model: engine cache path must be *relative*
        # to trt_ep_context_file_path (context model directory). Setting both to the same
        # relative string produces tensorrt-engines\gpu0\tensorrt-engines\gpu0 and mkdir fails.
        ctx_dir = self._tensorrt_gpu_cache_root()
        try:
            os.makedirs(ctx_dir, exist_ok=True)
            os.makedirs(os.path.join(ctx_dir, _TRT_REL_ENGINE_CACHE_DIR), exist_ok=True)
        except OSError:
            pass
        self.trt_ep_options["device_id"] = int(self._primary_cuda_device_ordinal())
        self.trt_ep_options["trt_ep_context_file_path"] = ctx_dir
        self.trt_ep_options["trt_engine_cache_path"] = _TRT_REL_ENGINE_CACHE_DIR
        self.trt_ep_options["trt_timing_cache_path"] = _TRT_REL_TIMING_CACHE_FILE

    def get_primary_torch_device(self) -> str:
        if self.device != "cuda" or not torch.cuda.is_available():
            return "cpu"
        return f"cuda:{int(self._primary_cuda_device_ordinal())}"

    def _session_phys_for_ort_load(self) -> int:
        """CUDA ordinal used when creating ORT/TRT sessions on the current thread."""
        if self.device != "cuda":
            return 0
        return int(self._primary_cuda_device_ordinal())

    def _ort_session_storage_key(self, model_name: str) -> str:
        """Key in ``self.models`` for the active ONNX session."""
        return model_name

    def _trt_ep_options_for_physical(self, phys_ord: int) -> dict:
        """Snapshot of TensorRT EP options for ``phys_ord`` (does not mutate ``self.trt_ep_options``)."""
        opts = dict(self.trt_ep_options)
        ctx_dir = self._tensorrt_cache_root_for_physical(phys_ord)
        try:
            os.makedirs(ctx_dir, exist_ok=True)
            os.makedirs(os.path.join(ctx_dir, _TRT_REL_ENGINE_CACHE_DIR), exist_ok=True)
        except OSError:
            pass
        opts["device_id"] = int(phys_ord)
        opts["trt_ep_context_file_path"] = ctx_dir
        opts["trt_engine_cache_path"] = _TRT_REL_ENGINE_CACHE_DIR
        opts["trt_timing_cache_path"] = _TRT_REL_TIMING_CACHE_FILE
        return opts

    def get_onnx_session(self, model_name: str):
        """Return the loaded InferenceSession for *model_name* on this thread's GPU (multi-GPU aware)."""
        storage_key = self._ort_session_storage_key(model_name)
        session = self.models.get(storage_key)
        if session is not None:
            self.touch_model_usage(model_name)
        return session

    def is_model_loaded(self, model_name: str) -> bool:
        """True if an ONNX or TensorRT-native session exists for *model_name*."""
        storage_key = self._ort_session_storage_key(model_name)
        if self.models.get(storage_key):
            return True
        if self.models_trt.get(storage_key) is not None:
            return True
        if model_name in compound_models_mapping:
            return all(
                self.is_model_loaded(sub)
                for sub in compound_models_mapping[model_name]
            )
        return False

    def get_trt_native_model(self, model_name: str):
        """TensorRT-native runtime object keyed like ONNX sessions (multi-GPU aware)."""
        return self.models_trt.get(self._ort_session_storage_key(model_name))

    # CUDA devices cannot appear or vanish while the process runs; this is asked
    # dozens of times per frame, so a positive answer is kept.
    _physical_cuda_count_cache: int = 0

    def _physical_cuda_device_count(self) -> int:
        cached = self._physical_cuda_count_cache
        if cached > 0:
            return cached
        if not torch.cuda.is_available():
            return 0
        try:
            count = max(0, int(torch.cuda.device_count()))
        except Exception:
            return 0
        if count > 0:
            self._physical_cuda_count_cache = count
        return count

    def get_ort_bind_device_type(self) -> str:
        """ORT IOBinding device string: cuda or cpu."""
        if self.device != "cuda":
            return "cpu"
        return "cuda"

    def get_ort_bind_input_cuda_device_id(self) -> int:
        """CUDA ordinal for bind_input when device_type is cuda."""
        return int(self.get_compute_cuda_device_id())

    def uses_cuda_ep_for_thread(self) -> bool:
        """Whether this thread should synchronize/use CUDA EP."""
        return self.device == "cuda" and torch.cuda.is_available()

    def get_configured_gpu_count(self) -> int:
        if self.device != "cuda":
            return 1
        phy = self._physical_cuda_device_count()
        return max(1, phy) if phy > 0 else 1

    def clamp_gpu_index(self, requested_index: int) -> int:
        if self.device != "cuda":
            return 0
        phy = self._physical_cuda_device_count()
        if phy <= 0:
            return 0
        return max(0, min(int(requested_index), phy - 1))

    def get_active_ort_device_id(self) -> int:
        """Logical GPU index (emulation-aware) for routing and logs — not always a valid torch ordinal."""
        if self.device != "cuda":
            return 0
        thread_idx = getattr(self._thread_gpu_context, "gpu_index", None)
        if thread_idx is not None:
            return self.clamp_gpu_index(thread_idx)
        return self.clamp_gpu_index(self.gpu_index)

    def _logical_to_physical_cuda_index(self, logical_index: int) -> int:
        """Map a GPU index to a valid CUDA device ordinal for torch/ONNXRuntime."""
        return self.clamp_gpu_index(logical_index)

    def get_compute_cuda_device_id(self) -> int:
        """CUDA device ordinal for bindings, torch.cuda.device, and TRT/CUDA EP device_id."""
        return self._logical_to_physical_cuda_index(self.get_active_ort_device_id())

    def get_effective_torch_device(self) -> str:
        if self.device != "cuda" or not torch.cuda.is_available():
            return "cpu"
        return f"cuda:{self.get_compute_cuda_device_id()}"

    def set_thread_gpu_index(self, gpu_index: int) -> None:
        self._thread_gpu_context.gpu_index = self.clamp_gpu_index(gpu_index)

    def clear_thread_gpu_index(self) -> None:
        if hasattr(self._thread_gpu_context, "gpu_index"):
            delattr(self._thread_gpu_context, "gpu_index")

    def _sync_torch_cuda_device(self) -> None:
        if self.device != "cuda" or not torch.cuda.is_available():
            return
        try:
            torch.cuda.set_device(self.get_compute_cuda_device_id())
        except Exception:
            pass

    def _build_providers_for_name(self, provider_name: str):
        cuda_dev = self._logical_to_physical_cuda_index(
            self.clamp_gpu_index(self.gpu_index)
        )
        _cuda_opts = _cuda_ep_memory_options()
        _cuda_opts["device_id"] = cuda_dev
        cuda_provider = ("CUDAExecutionProvider", _cuda_opts)
        if provider_name in ("TensorRT", "TensorRT-Engine"):
            return [
                ("TensorrtExecutionProvider", self.trt_ep_options),
                cuda_provider,
                ("CPUExecutionProvider"),
            ]
        if provider_name == "CUDA":
            return [cuda_provider, ("CPUExecutionProvider")]
        if provider_name == "CPU":
            return [("CPUExecutionProvider")]
        raise ValueError(f"Unknown provider: {provider_name}")

    def set_gpu_index(
        self, gpu_index: int, *, reconfigure_providers: bool = True
    ) -> int:
        resolved = self.clamp_gpu_index(gpu_index)
        self.gpu_index = resolved
        self._refresh_trt_options_for_gpu()
        self._sync_torch_cuda_device()
        if reconfigure_providers:
            self.providers = self._build_providers_for_name(self.provider_name)
        return resolved

    def switch_providers_priority(self, provider_name):
        """
        Reconfigures the ONNX Runtime provider list and the active device.

        Supported values for *provider_name*: ``"TensorRT"``, ``"TensorRT-Engine"``,
        ``"CUDA"``, ``"CPU"``.  Raises ``RuntimeError`` if TensorRT is requested but
        not installed, and ``ValueError`` for any unknown provider name.

        Returns:
            str: The resolved provider name (may differ from the input when TensorRT
                 is downgraded due to a version constraint).
        """
        self.forget_cancelled_builds()
        # Release existing ORT sessions whenever the provider is changed so that
        # GPU memory from the old provider is freed before new sessions are allocated.
        _prev_force = self.force_unload_in_progress
        self.force_unload_in_progress = True
        try:
            self.face_detectors.unload_models()
            self.face_masks.unload_models()
            self.face_mattings.unload_models()
            self.face_attributes.unload_models()
            self.face_swappers.unload_models()
            self.face_landmark_detectors.unload_models()
            self.face_restorers.unload_models()
            self._model_pending_unload_mono.clear()
        finally:
            self.force_unload_in_progress = _prev_force

        match provider_name:
            case "TensorRT" | "TensorRT-Engine":
                # MP-04: guard against TensorRT not being installed
                if not TENSORRT_AVAILABLE or trt is None:
                    raise RuntimeError("TensorRT is not installed.")
                self._refresh_trt_options_for_gpu()
                providers = self._build_providers_for_name(provider_name)
                self.device = "cuda"
                if (
                    version.parse(trt.__version__) < version.parse("10.2.0")
                    and provider_name == "TensorRT-Engine"
                ):
                    print(
                        "[WARN] TensorRT-Engine provider cannot be used when TensorRT version is lower than 10.2.0."
                    )
                    provider_name = "TensorRT"
                    providers = self._build_providers_for_name(provider_name)

            case "CPU":
                providers = self._build_providers_for_name("CPU")
                self.device = "cpu"
            case "CUDA":
                providers = self._build_providers_for_name("CUDA")
                self.device = "cuda"
            case _:
                # MP-22: raise on unknown provider name
                raise ValueError(f"Unknown provider: {provider_name}")

        self.providers = providers
        self.provider_name = provider_name
        self._sync_torch_cuda_device()
        self.lp_mask_crop = self.lp_mask_crop.to(self.device)
        # Also move auxiliary tensors that are used alongside lp_mask_crop so
        # they remain on the same device and do not cause device-mismatch errors.
        self.lp_mask_crop_latent = self.lp_mask_crop_latent.to(self.device)
        self.alphas_cumprod_torch = self.alphas_cumprod_torch.to(self.device)

        return self.provider_name

    def _get_ort_cuda_lock_for_session(self, session) -> threading.Lock:
        """Global ORT lock (default) or per-InferenceSession lock (experimental)."""
        if not _env_truthy("VISIOMASTER_ORT_PER_SESSION_LOCK"):
            return self.ort_cuda_inference_lock
        if not self._ort_per_session_lock_warned:
            self._ort_per_session_lock_warned = True
            print(
                "[WARN] VISIOMASTER_ORT_PER_SESSION_LOCK=1: different ORT sessions may "
                "run CUDA concurrently; validate stability (CUDA 906 / graph capture).",
                flush=True,
            )
        with self._ort_session_inference_locks_mutex:
            lk = self._ort_session_inference_locks.get(session)
            if lk is None:
                lk = threading.Lock()
                self._ort_session_inference_locks[session] = lk
            return lk

    def _get_ort_cuda_lock_for_device(self, device_id: int) -> threading.Lock:
        with self._ort_cuda_device_locks_mutex:
            lk = self._ort_cuda_device_locks.get(device_id)
            if lk is None:
                lk = threading.Lock()
                self._ort_cuda_device_locks[device_id] = lk
            return lk

    def _log_ort_pipeline_metrics(self) -> None:
        with self._ort_metrics_lock:
            c = self._ort_inference_calls
            wait = self._ort_lock_wait_s_accum
            held = self._ort_lock_held_s_accum
        if c <= 0:
            return
        print(
            f"[PIPELINE-METRICS] ort_iobinding_calls={c} "
            f"avg_lock_wait_ms={(wait / c) * 1000.0:.4f} "
            f"avg_ort_held_ms={(held / c) * 1000.0:.4f}",
            flush=True,
        )

    def get_ort_pipeline_metrics_snapshot(self) -> Dict[str, float]:
        """Cumulative averages since last reset (for VISIOMASTER_PIPELINE_METRICS)."""
        with self._ort_metrics_lock:
            c = float(self._ort_inference_calls)
            if c <= 0.0:
                return {"calls": 0.0, "avg_lock_wait_ms": 0.0, "avg_ort_held_ms": 0.0}
            return {
                "calls": c,
                "avg_lock_wait_ms": (self._ort_lock_wait_s_accum / c) * 1000.0,
                "avg_ort_held_ms": (self._ort_lock_held_s_accum / c) * 1000.0,
            }

    def reset_ort_pipeline_metrics(self) -> None:
        with self._ort_metrics_lock:
            self._ort_lock_wait_s_accum = 0.0
            self._ort_lock_held_s_accum = 0.0
            self._ort_inference_calls = 0

    def request_ort_arena_shrink(self) -> None:
        """Ask each CUDA session to release unused arena memory on its next run.

        No-op unless the active provider is CUDA. TensorRT and CPU do not keep
        this arena.
        """
        self._ort_arena_shrink.request(enabled=self.provider_name == "CUDA")

    def _take_ort_arena_shrink_options(self, session: Any) -> Any:
        """RunOptions that shrink this session once per shrink request, or None."""

        def _make(gpu_id: int) -> Any:
            run_options = onnxruntime.RunOptions()
            run_options.add_run_config_entry(
                "memory.enable_memory_arena_shrinkage", f"gpu:{gpu_id}"
            )
            return run_options

        return self._ort_arena_shrink.take_options(
            session,
            gpu_id=int(self.get_compute_cuda_device_id()),
            make_options=_make,
        )

    def _run_session_iobinding(self, session: Any, io_binding: Any) -> None:
        run_options = self._take_ort_arena_shrink_options(session)
        if run_options is None:
            session.run_with_iobinding(io_binding)
        else:
            session.run_with_iobinding(io_binding, run_options)

    @contextmanager
    def torch_model_run(self):
        """Around a PyTorch model that runs no ONNX one inside, for the time per step."""
        with model_run():
            if self.device != "cuda" or not model_must_be_alone():
                yield
                return
            with self.ort_cuda_inference_lock:
                torch.cuda.synchronize(self.get_compute_cuda_device_id())
                model_starts(True)
                yield

    @model_run()
    def run_session_with_iobinding(self, session, io_binding) -> None:
        """Run ORT with IO binding; serialized on CUDA (global or per-session)."""
        if self.device != "cuda":
            self._run_session_iobinding(session, io_binding)
            return
        metrics_on = _env_truthy("VISIOMASTER_PIPELINE_METRICS")
        try:
            interval = max(
                1, int(os.environ.get("VISIOMASTER_PIPELINE_METRICS_INTERVAL", "200"))
            )
        except ValueError:
            interval = 200
        active_gpu_id = self.get_compute_cuda_device_id()
        lock = (
            self._get_ort_cuda_lock_for_device(active_gpu_id)
            if _env_truthy("VISIOMASTER_ORT_PER_GPU_LOCK")
            else self._get_ort_cuda_lock_for_session(session)
        )
        t0 = time.perf_counter()
        lock.acquire()
        t1 = time.perf_counter()
        if metrics_on:
            with self._ort_metrics_lock:
                self._ort_lock_wait_s_accum += t1 - t0
        _vram_dbg = self._vram_trace_enabled
        _dev_before = self.device_used_gb() if _vram_dbg else 0.0
        try:
            with torch.cuda.device(active_gpu_id):
                if model_must_be_alone():
                    # Every other model waits for the same lock, unless it was split.
                    torch.cuda.synchronize(active_gpu_id)
                    model_starts(lock is self.ort_cuda_inference_lock)
                self._run_session_iobinding(session, io_binding)
        finally:
            if _vram_dbg:
                _dev_after = self.device_used_gb()
                if _dev_after - _dev_before > 0.02:
                    _mname = "?"
                    try:
                        for _k, _v in list(self.models.items()):
                            if _v is session:
                                _mname = _k
                                break
                        else:
                            for _k, _v in list(self.models_trt.items()):
                                if _v is session:
                                    _mname = _k
                                    break
                    except Exception:
                        pass
                    print(
                        f"[VRAM] INFER-GROWTH {_mname}: device_used "
                        f"{_dev_before:.2f} -> {_dev_after:.2f}GB "
                        f"(+{_dev_after - _dev_before:.2f}GB)",
                        flush=True,
                    )
            t2 = time.perf_counter()
            if metrics_on:
                with self._ort_metrics_lock:
                    self._ort_lock_held_s_accum += t2 - t1
                    self._ort_inference_calls += 1
                    n = self._ort_inference_calls
            else:
                n = 0
            lock.release()
            if metrics_on and n > 0 and n % interval == 0:
                self._log_ort_pipeline_metrics()

    def set_number_of_threads(self, value):
        """Sets the ONNX thread count. TRT engine reloading is no longer needed here."""
        self.nThreads = value

    def _gpu_memory_mb_for_cuda_index(self, cuda_index: int) -> tuple[int, int]:
        """``(used_MB, total_MB)`` for one CUDA ordinal (aligned with ``torch.cuda`` device id).

        Uses ``torch.cuda.mem_get_info`` so totals match ``get_device_name`` and ORT/CUDA
        routing. On Windows, ``nvidia-smi -i=N`` often uses a different GPU order than CUDA.
        """
        idx = int(cuda_index)
        if (
            not torch.cuda.is_available()
            or idx < 0
            or idx >= int(torch.cuda.device_count())
        ):
            return 0, 0
        try:
            free_b, total_b = torch.cuda.mem_get_info(idx)
            total_mb = max(1, int(total_b) // (1024 * 1024))
            used_mb = max(0, int(total_b - free_b) // (1024 * 1024))
            return used_mb, total_mb
        except Exception:
            try:
                props = torch.cuda.get_device_properties(idx)
                total_mb = max(1, int(props.total_memory) // (1024 * 1024))
                used_mb = max(0, int(torch.cuda.memory_reserved(idx)) // (1024 * 1024))
                return used_mb, total_mb
            except Exception:
                return 0, 0

    def get_all_gpus_memory_mb(self) -> list[tuple[int, int]]:
        """
        Returns ``[(used_MB, total_MB), ...]`` for each CUDA GPU (ordinal order).

        Per-CUDA-index via ``torch.cuda`` (same ordinals as device names and multi-GPU routing).
        """
        if not torch.cuda.is_available():
            return [(0, 0)]
        n = int(torch.cuda.device_count())
        if n <= 0:
            return [(0, 0)]
        return [self._gpu_memory_mb_for_cuda_index(i) for i in range(n)]

    def get_gpu_memory(self):
        """
        Returns GPU memory usage as ``(used_MB, total_MB)`` for the **primary** GPU in settings.

        Uses the same per-CUDA rows as the VRAM progress bars.  Returns ``(0, 0)`` when no GPU.
        """
        rows = self.get_all_gpus_memory_mb()
        if not rows:
            return 0, 0
        idx = self._logical_to_physical_cuda_index(self.clamp_gpu_index(self.gpu_index))
        if idx < len(rows):
            return rows[idx][0], rows[idx][1]
        return rows[0][0], rows[0][1]

    def clear_gpu_memory(self):
        """
        Force-unloads every loaded model (ONNX, DFM, KV Extractor, CLIP) and
        releases all GPU memory.

        Bypasses the KeepModelsAliveToggle by temporarily setting
        ``force_unload_in_progress = True``.  Stops any active video processing first
        to ensure no worker threads are using the models during unload.
        """
        print("[INFO] Clearing GPU Memory: Unloading all models...")
        self.forget_cancelled_builds()
        self.main_window.video_processor.stop_processing()  # Ensure no workers are active
        self.request_ort_arena_shrink()

        # Set the force_unload flag to bypass the 'KeepModelsAlive' check
        self.force_unload_in_progress = True
        try:
            # Explicitly call unloaders for each category
            self.face_detectors.unload_models()
            self.face_landmark_detectors.unload_models()
            self.face_masks.unload_models()
            self.face_mattings.unload_models()
            self.face_attributes.unload_models()
            self.face_restorers.unload_models()
            self.face_swappers.unload_models()
            self.frame_enhancers.unload_models()
            self.frame_enhancers.unload_rife_preview_model()
            self.frame_enhancers.unload_nvidia_preview_framegen()
            self.frame_enhancers.unload_nvidia_input_upscaler()
            self.face_editors.unload_models()
            self.perform_recast.unload_models()
            self.unload_musetalk()
            self.unload_pipeline_upscaler()

            # Unload any remaining models in the main dictionaries
            self.delete_models()
            self.delete_models_dfm()

            # Unload the Clip and KV Extractor models specifically
            self.unload_kv_extractor()
            if self.clip_session:
                del self.clip_session
                self.clip_session = []
            self._model_pending_unload_mono.clear()
        finally:
            self.force_unload_in_progress = False

        # Finally, clear caches
        print("[INFO] Running garbage collection and clearing CUDA cache.")
        clear_static_grid_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("[INFO] GPU Memory Cleared.")

    # --- KV Extractor (Thread-Safe Loading) ---

    def get_kv_map_for_face(
        self, input_face_image_pil: "Image.Image"
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Loads the KV Extractor, extracts K/V maps, and unloads.
        Callers are responsible for holding kv_extraction_lock around this call.
        """
        kv_map = {}
        try:
            # 1. Load the extractor
            self.ensure_kv_extractor_loaded()

            if self.kv_extractor is None:
                raise RuntimeError("KV Extractor model failed to load.")

            # 2. Perform the extraction
            print("[INFO] Extracting K/V from reference image...")
            kv_map = self.kv_extractor.extract_kv(input_face_image_pil)
            print(
                f"[INFO] Successfully extracted K/V for {len(kv_map)} attention layers."
            )

        except Exception as e:
            print(f"[ERROR] Failed the K/V extraction: {e}")
            traceback.print_exc()
            kv_map = {}  # Return empty map if failed

        finally:
            # 3. Unload the extractor
            self.unload_kv_extractor()

        return kv_map

    def ensure_kv_extractor_loaded(self):
        """
        Guarantees that the KVExtractor (Ref-LDM) model is loaded and ready.

        Downloads the required config and checkpoint files on first use, then
        instantiates ``KVExtractor`` inside the model lock.  Safe to call multiple
        times; no-ops when the extractor is already loaded.
        """
        # MP-25: Check file existence and download outside lock to avoid blocking
        # other threads during potentially slow network I/O.
        base_path = "model_assets/ref-ldm_embedding"
        configs_path = os.path.join(base_path, "configs")
        ckpts_path = os.path.join(base_path, "ckpts")
        os.makedirs(configs_path, exist_ok=True)
        os.makedirs(ckpts_path, exist_ok=True)

        ref_ldm_files = {
            "configs/ldm.yaml": "https://raw.githubusercontent.com/Glat0s/ref-ldm-onnx/slim-fast/configs/ldm.yaml",
            "configs/refldm.yaml": "https://raw.githubusercontent.com/Glat0s/ref-ldm-onnx/slim-fast/configs/refldm.yaml",
            "configs/vqgan.yaml": "https://raw.githubusercontent.com/Glat0s/ref-ldm-onnx/slim-fast/configs/vqgan.yaml",
            "ckpts/refldm.ckpt": "https://github.com/ChiWeiHsiao/ref-ldm/releases/download/1.0.0/refldm.ckpt",
            "ckpts/vqgan.ckpt": "https://github.com/ChiWeiHsiao/ref-ldm/releases/download/1.0.0/vqgan.ckpt",
        }

        for rel_path, url in ref_ldm_files.items():
            full_path = os.path.join(base_path, rel_path)
            if not is_file_exists(full_path):
                print(
                    f"[INFO] Downloading ReF-LDM file: {os.path.basename(full_path)}..."
                )
                download_file(os.path.basename(full_path), full_path, None, url)

        config_path = os.path.join(configs_path, "refldm.yaml")
        model_path = os.path.join(ckpts_path, "refldm.ckpt")
        vae_path = os.path.join(ckpts_path, "vqgan.ckpt")

        if not all(os.path.exists(p) for p in [config_path, model_path, vae_path]):
            print(
                "[ERROR] ReF-LDM model files not found even after download attempt. Cannot load KV Extractor."
            )
            return

        # MP-25: Only lock during the final KVExtractor instantiation.
        with self.model_lock:
            if self.kv_extractor is not None:
                return  # Already loaded (another thread may have loaded it)

            try:
                print("[INFO] Loading KV Extractor...")
                self.kv_extractor = KVExtractor(
                    model_config_path=config_path,
                    model_ckpt_path=model_path,
                    vae_ckpt_path=vae_path,
                    device=self.device,
                )
                print("[INFO] KV Extractor loaded.")
            except Exception as e:
                print(f"[ERROR] Failed to load KV Extractor: {e}")
                traceback.print_exc()
                self.kv_extractor = None

    def ensure_denoiser_models_loaded(self):
        """Loads the UNet and VAE models if they are not already loaded."""
        with self.model_lock:
            unet_model_name = self.main_window.fixed_unet_model_name
            vae_encoder_name = "RefLDMVAEEncoder"
            vae_decoder_name = "RefLDMVAEDecoder"

            if not self.get_onnx_session(unet_model_name):
                self.load_model(unet_model_name)

            if not self.get_onnx_session(vae_encoder_name):
                self.load_model(vae_encoder_name)

            if not self.get_onnx_session(vae_decoder_name):
                self.load_model(vae_decoder_name)

    def unload_denoiser_models(self):
        """Unloads the UNet and VAE models."""
        with self.model_lock:
            print("[INFO] Unloading denoiser models (UNet, VAEs)...")
            self.unload_model(self.main_window.fixed_unet_model_name)
            self.unload_model("RefLDMVAEEncoder")
            self.unload_model("RefLDMVAEDecoder")

    def unload_kv_extractor(self):
        """Unloads the KVExtractor model and clears associated memory."""
        with self.model_lock:
            if self.kv_extractor is not None:
                print("[INFO] Unloading KV Extractor...")
                del self.kv_extractor
                self.kv_extractor = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # --- Wrapper Unloaders ---

    def unload_face_detector_models(self):
        """Unloads the active face detector model under the model lock."""
        with self.model_lock:
            self.face_detectors.unload_models()

    def unload_face_landmark_detector_models(self):
        """Unloads the active face landmark detector model under the model lock."""
        with self.model_lock:
            self.face_landmark_detectors.unload_models()

    def unload_face_editor_models(self):
        """Unloads all loaded face editor models under the model lock."""
        with self.model_lock:
            self.face_editors.unload_models()

    def unload_perform_recast_models(self):
        """Unloads all loaded PerformRecast (Recast mode) models under the lock."""
        with self.model_lock:
            self.perform_recast.unload_models()

    def ensure_musetalk_loaded(self, compile: bool | None = None) -> bool:
        """Lazy-load MuseTalk engine. Activation is controlled by the UI toggle.

        ``compile`` is the resolved torch.compile preference. When omitted, it is
        taken from ``VISOFUSION_MUSETALK_COMPILE`` (if set) else Settings →
        ``MuseTalkCompileToggle``. Returns False if optional deps/weights are missing.
        """
        try:
            from app.processors.pytorch_extras.musetalk import (
                MuseTalkEngine,
                musetalk_compile_enabled,
            )

            if compile is None:
                control = getattr(self.main_window, "control", None) or {}
                compile = musetalk_compile_enabled(control)
            if self.musetalk_engine is None:
                self.musetalk_engine = MuseTalkEngine()
                # MuseTalk infers on its own thread, so it must stand still while
                # another model captures a CUDA graph: submitting work to a
                # capturing stream fails and poisons the context.
                self.musetalk_engine.gpu_capture_lock = self.cuda_graph_capture_lock
            if self.musetalk_engine.is_loaded:
                return True
            device = "cuda" if str(self.device).startswith("cuda") else "cpu"
            return bool(
                self.musetalk_engine.load(
                    device=device, use_float16=True, compile=bool(compile)
                )
            )
        except Exception as e:
            from app.processors.pytorch_extras.musetalk.paths import (
                format_musetalk_load_error,
            )

            print(f"[WARN] ensure_musetalk_loaded failed: {format_musetalk_load_error(e)}")
            return False

    def unload_musetalk(self) -> None:
        """Unload MuseTalk weights if present (no-op when never loaded)."""
        engine = getattr(self, "musetalk_engine", None)
        if engine is None:
            return
        try:
            engine.unload()
        except Exception as e:
            print(f"[WARN] MuseTalk unload failed: {e}")
        self.musetalk_engine = None

    def ensure_pipeline_upscaler_loaded(self, model_type: str | None = None) -> bool:
        """Lazy-load FlashVSR / SeedVR2 last-stage upscaler. Returns False on failure."""
        try:
            from app.processors.pytorch_extras.pipeline_upscaler import (
                PipelineUpscalerEngine,
                pipeline_upscaler_type,
            )

            control = getattr(self.main_window, "control", None) or {}
            kind = model_type or pipeline_upscaler_type(control)
            if self.pipeline_upscaler_engine is None:
                self.pipeline_upscaler_engine = PipelineUpscalerEngine()
                self.pipeline_upscaler_engine.gpu_capture_lock = (
                    self.cuda_graph_capture_lock
                )
            if (
                self.pipeline_upscaler_engine.is_loaded
                and getattr(self.pipeline_upscaler_engine, "_loaded_type", None) == kind
            ):
                return True
            device = "cuda" if str(self.device).startswith("cuda") else "cpu"
            return bool(self.pipeline_upscaler_engine.load(kind, device=device))
        except Exception as e:
            from app.processors.pytorch_extras.pipeline_upscaler.paths import (
                format_load_error,
            )

            print(
                f"[WARN] ensure_pipeline_upscaler_loaded failed: {format_load_error(e)}"
            )
            return False

    def unload_pipeline_upscaler(self) -> None:
        """Unload last-stage upscaler weights if present (no-op when never loaded)."""
        engine = getattr(self, "pipeline_upscaler_engine", None)
        if engine is None:
            return
        try:
            engine.unload()
        except Exception as e:
            print(f"[WARN] Pipeline upscaler unload failed: {e}")
        self.pipeline_upscaler_engine = None

    def purge_unused_restorers(self) -> None:
        """Unload restorer sessions no face, slot, or the detailer still requests."""
        from app.processors.face_restorers import RESTORER_MODEL_MAP
        from app.processors.models_data import compound_models_mapping

        names = set(RESTORER_MODEL_MAP.values())
        names.update(compound_models_mapping)
        for canonical_name in names:
            if canonical_name in compound_models_mapping:
                loaded = any(
                    self.models.get(sub) is not None
                    for sub in compound_models_mapping[canonical_name]
                )
            else:
                loaded = self.models.get(canonical_name) is not None
            if loaded and not self.is_model_active_in_ui(canonical_name):
                self.unload_model(canonical_name, force_immediate=True)

    def is_model_active_in_ui(
        self, model_name: str | tuple[str, ...] | list[str]
    ) -> bool:
        """Whether any mapped UI toggle still requests this model.

        Restorer names are matched against the selected combo, including the
        Face Detailer. Other models use MODELS_TOGGLE_MAP. Models absent from
        that map stay loaded: detectors and swappers have no toggle of their own.
        """
        from app.processors.face_restorers import RESTORER_MODEL_MAP
        from app.processors.models_data import compound_models_mapping
        from app.ui.widgets.models_toggle_data import MODELS_TOGGLE_MAP

        if isinstance(model_name, (tuple, list, set, frozenset)):
            return any(self.is_model_active_in_ui(m) for m in model_name)

        default_params: Dict[str, Any] = {}
        if hasattr(self.main_window, "default_parameters"):
            dp = getattr(self.main_window, "default_parameters")
            if hasattr(dp, "data") and isinstance(dp.data, dict):
                default_params = dict(dp.data)
            elif isinstance(dp, dict):
                default_params = dict(dp)

        try:
            params = dict(getattr(self.main_window, "parameters", {}))
            ctrl = dict(getattr(self.main_window, "control", {}))
        except Exception:
            params = getattr(self.main_window, "parameters", {})
            ctrl = getattr(self.main_window, "control", {})

        def _is_truthy(val: Any) -> bool:
            if isinstance(val, str):
                return val.lower() in ("true", "1", "yes", "on")
            return bool(val)

        canonical = None
        if model_name in compound_models_mapping:
            canonical = model_name
        else:
            for parent, subs in compound_models_mapping.items():
                if model_name in subs:
                    canonical = parent
                    break
        if canonical is None:
            if model_name in RESTORER_MODEL_MAP:
                canonical = RESTORER_MODEL_MAP[model_name]
            elif model_name in set(RESTORER_MODEL_MAP.values()):
                canonical = model_name

        if canonical is not None:

            def _selection_matches(selection: Any) -> bool:
                if not isinstance(selection, str):
                    return False
                mapped = RESTORER_MODEL_MAP.get(selection, selection)
                return mapped == canonical or selection == canonical

            def _dict_requests(data: Any) -> bool:
                if not hasattr(data, "get"):
                    return False
                checks = (
                    (
                        "FaceDetailerEnableToggle",
                        "FaceDetailerRestorerTypeSelection",
                        "GPEN-1024",
                    ),
                    ("FaceRestorerEnableToggle", "FaceRestorerTypeSelection", None),
                    ("FaceRestorerEnable2Toggle", "FaceRestorerType2Selection", None),
                )
                for toggle, selection_key, default_selection in checks:
                    if not _is_truthy(data.get(toggle, False)):
                        continue
                    selection = data.get(selection_key, default_selection)
                    if _selection_matches(selection):
                        return True
                return False

            sources = [ctrl, default_params, params]
            if hasattr(params, "values"):
                sources.extend(params.values())
            for source in sources:
                data = source
                if hasattr(source, "data") and isinstance(source.data, dict):
                    data = source.data
                if _dict_requests(data):
                    return True
            return False

        toggles = MODELS_TOGGLE_MAP.get(model_name)
        if not toggles:
            return True

        def _sources():
            yield ctrl
            yield params
            yield default_params
            if hasattr(params, "values"):
                yield from params.values()

        for toggle in toggles:
            target_key = toggle.key
            for source in _sources():
                data = source
                if hasattr(source, "data") and isinstance(source.data, dict):
                    data = source.data
                if hasattr(data, "get") and _is_truthy(data.get(target_key, False)):
                    if toggle.unless and data.get(toggle.unless[0]) == toggle.unless[1]:
                        continue
                    return True
        return False

    def unload_face_mask_models(self):
        """Unloads all loaded face mask models under the model lock."""
        with self.model_lock:
            self.face_masks.unload_models()

    def unload_face_matting_models(self) -> None:
        """Unloads MODNet tracked by the hair-matting pass."""
        self.face_mattings.unload_models()

    def unload_frame_enhancer_models(self):
        """Unloads all loaded frame enhancer models under the model lock."""
        with self.model_lock:
            self.frame_enhancers.unload_models()

    def unload_face_restorer_models(self):
        """Unloads all loaded face restorer models under the model lock."""
        with self.model_lock:
            self.face_restorers.unload_models()

    # --- Static Math Helpers ---

    @staticmethod
    def print_tensor_stats(tensor: torch.Tensor, name: str, enabled: bool = True):
        if not enabled:
            return
        if isinstance(tensor, torch.Tensor):
            if tensor.dtype == torch.uint8:
                tensor_float = tensor.float() / 255.0
                print(
                    f"DEBUG DENOISER STATS for {name}: shape={tensor.shape}, dtype={tensor.dtype}, device={tensor.device}, min={tensor.min().item():.4f}, max={tensor.max().item():.4f}, mean={tensor_float.mean().item():.4f}, std={tensor_float.std().item():.4f} (stats on [0,1] float)"
                )
            elif tensor.dtype == torch.float16 or tensor.dtype == torch.float32:
                print(
                    f"DEBUG DENOISER STATS for {name}: shape={tensor.shape}, dtype={tensor.dtype}, device={tensor.device}, min={tensor.min().item():.4f}, max={tensor.max().item():.4f}, mean={tensor.mean().item():.4f}, std={tensor.std().item():.4f}"
                )
            else:
                print(
                    f"DEBUG DENOISER STATS for {name}: shape={tensor.shape}, dtype={tensor.dtype}, device={tensor.device} (stats not computed for this dtype)"
                )
        else:
            print(
                f"DEBUG DENOISER STATS for {name}: Not a tensor, type is {type(tensor)}"
            )

    @staticmethod
    def make_beta_schedule(
        schedule, n_timestep, linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3
    ) -> np.ndarray:
        if schedule == "linear":
            betas = (
                torch.linspace(
                    linear_start**0.5, linear_end**0.5, n_timestep, dtype=torch.float64
                )
                ** 2
            )
        elif schedule == "cosine":
            timesteps = (
                torch.arange(n_timestep + 1, dtype=torch.float64) / n_timestep
                + cosine_s
            )
            alphas = timesteps / (1 + cosine_s) * np.pi / 2  # type: ignore
            alphas = torch.cos(alphas).pow(2)
            alphas = alphas / alphas[0]
            betas = 1 - alphas[1:] / alphas[:-1]
            betas = np.clip(betas.numpy(), a_min=0, a_max=0.999)  # type: ignore
        elif schedule == "sqrt_linear":
            betas = torch.linspace(
                linear_start, linear_end, n_timestep, dtype=torch.float64
            )
        elif schedule == "sqrt":
            betas = (
                torch.linspace(
                    linear_start, linear_end, n_timestep, dtype=torch.float64
                )
                ** 0.5
            )
        else:
            raise ValueError(f"schedule '{schedule}' unknown.")
        return betas.numpy() if isinstance(betas, torch.Tensor) else betas

    @staticmethod
    def make_ddim_timesteps(
        ddim_discr_method: str,
        num_ddim_timesteps: int,
        num_ddpm_timesteps: int,
        verbose: bool = True,
    ) -> np.ndarray:
        if ddim_discr_method == "uniform":
            c = num_ddpm_timesteps // num_ddim_timesteps
            if c == 0:
                c = 1
            ddim_timesteps = np.asarray(list(range(0, num_ddpm_timesteps, c)))
        elif ddim_discr_method == "uniform_trailing":
            c = num_ddpm_timesteps // num_ddim_timesteps
            if c == 0:
                c = 1
            ddim_timesteps = np.arange(num_ddpm_timesteps, 0, -c).astype(int)[::-1] - 2
            ddim_timesteps = np.clip(ddim_timesteps, 0, num_ddpm_timesteps - 1)
        elif ddim_discr_method == "quad":
            ddim_timesteps = (
                (np.linspace(0, np.sqrt(num_ddpm_timesteps * 0.8), num_ddim_timesteps))
                ** 2
            ).astype(int)
        else:
            raise NotImplementedError(
                f'There is no ddim discretization method called "{ddim_discr_method}"'
            )

        steps_out = np.unique(ddim_timesteps)
        steps_out.sort()

        if verbose:
            print(f"Selected DDPM timesteps for DDIM sampler (0-indexed): {steps_out}")
        return steps_out

    @staticmethod
    def make_dpm_timesteps(
        num_steps: int,
        alphas_cumprod: np.ndarray,
        t_start: int = 900,
        t_end: int = 1,
    ) -> np.ndarray:
        """Strictly ascending DDPM indices spaced uniformly in log-SNR.

        Linear spacing makes the 2M extrapolation blow up near t = 0; uniform log-SNR
        keeps consecutive step sizes similar.
        """
        num_ddpm = len(alphas_cumprod)
        hi = max(0, min(int(t_start), num_ddpm - 1))
        lo = max(0, min(int(t_end), hi))
        n = max(1, min(int(num_steps), hi - lo + 1))
        if n == 1:
            return np.array([hi], dtype=np.int64)

        ac = np.clip(alphas_cumprod, 1e-8, 1.0 - 1e-8)
        lambdas = 0.5 * (np.log(ac) - np.log(1.0 - ac))
        sub_lambdas = lambdas[lo : hi + 1]
        targets = np.linspace(lambdas[lo], lambdas[hi], n)
        raw = [lo + int(np.argmin(np.abs(sub_lambdas - value))) for value in targets]
        return np.unique(np.asarray(raw, dtype=np.int64))

    @staticmethod
    def make_dpm2m_coefficients(
        dpm_timesteps: np.ndarray, alphas_cumprod: np.ndarray
    ) -> list[tuple[float, float, float, float, float]]:
        """Per-step DPM-Solver++ (2M) coefficients, from the noisiest step down.

        Each item is (alpha, sigma, sigma_ratio, coeff_x0, inv_2r). inv_2r is 0 on
        first-order steps; the last step only predicts x0 and has no update.
        """
        ac = np.clip(
            alphas_cumprod[np.flip(dpm_timesteps)].astype(np.float64), 1e-8, 1.0 - 1e-8
        )
        alpha, sigma = np.sqrt(ac), np.sqrt(1.0 - ac)
        lam = np.log(alpha) - np.log(sigma)
        n = len(ac)
        coefficients = []
        for k in range(n):
            sigma_ratio = coeff_x0 = inv_2r = 0.0
            if k < n - 1:
                h = lam[k + 1] - lam[k]
                sigma_ratio = sigma[k + 1] / sigma[k]
                coeff_x0 = -alpha[k + 1] * np.expm1(-h)
                # Short schedules finish with a first-order step for stability.
                if k >= 1 and not (n < 15 and k == n - 2):
                    inv_2r = min(h / (2.0 * (lam[k] - lam[k - 1])), 0.55)
            coefficients.append(
                (
                    float(alpha[k]),
                    float(sigma[k]),
                    float(sigma_ratio),
                    float(coeff_x0),
                    float(inv_2r),
                )
            )
        return coefficients

    @staticmethod
    def make_ddim_sampling_parameters(
        alphacums: np.ndarray,
        ddim_timesteps: np.ndarray,
        eta: float,
        verbose: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _prev_t = np.concatenate(
            ([-1], ddim_timesteps[:-1])
        )  # Use -1 to signify "before first step"
        _alphas_prev = np.array([alphacums[pt] if pt != -1 else 1.0 for pt in _prev_t])
        _alphas = alphacums[ddim_timesteps]
        sigmas = eta * np.sqrt(
            (1 - _alphas_prev) / (1 - _alphas) * (1 - _alphas / _alphas_prev)
        )
        sigmas = np.nan_to_num(sigmas, nan=0.0)
        return sigmas, _alphas, _alphas_prev

    # --- Processing Wrappers ---

    def apply_vgg_mask_simple(
        self,
        swapped_face: torch.Tensor,  # [3,512,512] uint8
        original_face: torch.Tensor,  # [3,512,512] uint8
        swap_mask_128: torch.Tensor,  # [1,128,128] float mask (0..1)
        center_pct: float,  # 0..100, e.g. parameters['VGGMaskThresholdSlider']
        softness_pct: float,  # 0..100, e.g. parameters['VGGMaskSoftnessSlider']
        feature_layer: str = "combo_relu3_3_relu3_1",
        mode: str = "smooth",  # 'smooth' (smoothstep) or 'linear'
    ):
        """
        Returns:
          mask_vgg: [1,512,512] float 0..1 (soft difference mask)
          diff_norm_texture: [1,128,128] float 0..1 (normalized raw difference in 128 resolution)
        """
        # 1) Get raw difference via existing ONNX pipeline in 128x128 (without mapping).
        #    We use apply_perceptual_diff_onnx in pass-through mode (ExcludeVGGMaskEnableToggle=False),
        #    and ignore the complex threshold parameters (they are replaced below).
        dummy_lower = 0.0
        dummy_upper = 1.0
        dummy_upper_v = 1.0
        dummy_middle_v = 0.5

        diff_mapped_128, diff_norm_128 = self.apply_perceptual_diff_onnx(
            swapped_face,
            original_face,
            swap_mask_128,
            dummy_lower,
            0.0,
            dummy_upper,
            dummy_upper_v,
            dummy_middle_v,
            feature_layer,
            ExcludeVGGMaskEnableToggle=False,
        )
        # diff_norm_128: [1,128,128] in [0..1]
        d = diff_mapped_128.squeeze(0)  # [128,128]

        # 2) Two-slider-Mapping -> lower/upper threshold derived from (center, softness)
        center = float(center_pct) / 100.0  # 0..1
        softness = float(softness_pct) / 100.0  # 0..1

        # Width of the transition band (practical values):
        #  - Min width 0.04, Max width 0.40
        band = 0.04 + 0.36 * softness
        lo = max(0.0, center - band * 0.5)
        hi = min(1.0, center + band * 0.5)

        # 3) Curve Shape
        x = (d - lo) / max(1e-6, (hi - lo))
        x = x.clamp(0.0, 1.0)
        if mode == "smooth":
            # Smoothstep
            x = x * x * (3.0 - 2.0 * x)
        # else: 'linear' -> x remains linear

        # 4) Upscale to 512x512 (bilinear)
        x_512 = torch.nn.functional.interpolate(
            x.unsqueeze(0).unsqueeze(0),
            size=(512, 512),
            mode="bilinear",
            align_corners=True,
        ).squeeze(0)

        return x_512.clamp(0, 1), diff_norm_128

    def _align_cuda_input_tensor(self, t: torch.Tensor) -> torch.Tensor:
        """Move CUDA tensors onto the ORT primary/routed device for this thread.

        Background threads often use ``.to('cuda')`` (defaults to GPU 0) while EP
        sessions target Primary GPU — ORT then cannot find the CUDA allocator.
        """
        if not isinstance(t, torch.Tensor) or not t.is_cuda:
            return t
        if self.device != "cuda" or not torch.cuda.is_available():
            return t
        self._sync_torch_cuda_device()
        want = self.get_effective_torch_device()
        if want.startswith("cuda") and str(t.device) != want:
            return t.to(want, non_blocking=False)
        return t

    @timed(_detection_name, detection=True)
    def run_detect(
        self,
        img,
        detect_mode="RetinaFace",
        max_num=1,
        score=0.5,
        input_size=(512, 512),
        use_landmark_detection=False,
        landmark_detect_mode="203",
        landmark_score=0.5,
        from_points=False,
        rotation_angles=None,
        out_track_ids: list[int] | None = None,
        **kwargs,
    ):
        rotation_angles = rotation_angles or [0]
        if isinstance(img, torch.Tensor):
            img = self._align_cuda_input_tensor(img)
        return self.face_detectors.run_detect(
            img,
            detect_mode,
            max_num,
            score,
            input_size,
            use_landmark_detection,
            landmark_detect_mode,
            landmark_score,
            from_points,
            rotation_angles,
            out_track_ids=out_track_ids,
            **kwargs,
        )

    @timed("Landmarks", detection=True)
    def run_detect_landmark(
        self,
        img,
        bbox,
        det_kpss,
        detect_mode="203",
        score=0.5,
        from_points=False,
        **kwargs,
    ):
        return self.face_landmark_detectors.run_detect_landmark(
            img, bbox, det_kpss, detect_mode, score, from_points, **kwargs
        )

    @timed("Landmarks", detection=True)
    def run_detect_head_bboxes(
        self,
        img: torch.Tensor,
        score_threshold: float | None = None,
    ):
        """
        Whole-head boxes for a full frame (DEIMv2-Wholebody49), for the 'hrffa'
        landmark mode. Callers with a per-face loop run this once per frame and hand
        the result to run_detect_landmark as head_bboxes=, so the head detector fires
        once instead of once per face.
        """
        return self.face_landmark_detectors.detect_head_bboxes_wholebody49(
            img, score_threshold
        )

    def get_arcface_model(self, face_swapper_model):
        if face_swapper_model in arcface_mapping_model_dict:
            return arcface_mapping_model_dict[face_swapper_model]
        else:
            raise ValueError(f"Face swapper model {face_swapper_model} not found.")

    @timed("Face Recognition", detection=True)
    def run_recognize_direct(
        self, img, kps, similarity_type="Auto", arcface_model="Inswapper128ArcFace"
    ):
        if isinstance(img, torch.Tensor):
            img = self._align_cuda_input_tensor(img)
        return self.face_swappers.run_recognize_direct(
            img, kps, similarity_type, arcface_model
        )

    @timed("Face Recognition", detection=True)
    def run_recognize_direct_batch(
        self,
        img,
        kps_list,
        similarity_type="Auto",
        arcface_model="Inswapper128ArcFace",
    ):
        if isinstance(img, torch.Tensor):
            img = self._align_cuda_input_tensor(img)
        return self.face_swappers.run_recognize_direct_batch(
            img, kps_list, similarity_type, arcface_model
        )

    def calc_inswapper_latent(self, source_embedding):
        return self.face_swappers.calc_inswapper_latent(source_embedding)

    def run_inswapper(self, image, embedding, output):
        self.face_swappers.run_inswapper(image, embedding, output)

    def run_inswapper_ort_batched(self, images, embedding, output) -> bool:
        """See ``FaceSwappers.run_inswapper_ort_batched``."""
        return self.face_swappers.run_inswapper_ort_batched(images, embedding, output)

    def run_inswapper_batched(self, images, embedding, output):
        self.face_swappers.run_inswapper_batched(images, embedding, output)

    def calc_swapper_latent_iss(self, source_embedding, version="A"):
        return self.face_swappers.calc_swapper_latent_iss(source_embedding, version)

    def run_iss_swapper(self, image, embedding, output, version="A"):
        self.face_swappers.run_iss_swapper(image, embedding, output, version)

    def calc_swapper_latent_simswap512(self, source_embedding):
        return self.face_swappers.calc_swapper_latent_simswap512(source_embedding)

    def run_swapper_simswap512(self, image, embedding, output):
        self.face_swappers.run_swapper_simswap512(image, embedding, output)

    def calc_swapper_latent_ghost(self, source_embedding):
        return self.face_swappers.calc_swapper_latent_ghost(source_embedding)

    def calc_swapper_latent_alphaface(self, source_embedding):
        return self.face_swappers.calc_swapper_latent_alphaface(source_embedding)

    def run_swapper_ghostface(
        self, image, embedding, output, swapper_model="GhostFace-v2"
    ):
        self.face_swappers.run_swapper_ghostface(
            image, embedding, output, swapper_model
        )

    def run_swapper_alphaface(self, image, embedding, output):
        self.face_swappers.run_swapper_alphaface(image, embedding, output)

    def run_swapper_alphaface_batched(self, images, embedding, output):
        self.face_swappers.run_swapper_alphaface_batched(images, embedding, output)

    def calc_hyperswap_latent(self, source_embedding):
        return self.face_swappers.calc_hyperswap_latent(source_embedding)

    def run_hyperswap(
        self, image, embedding, output, swapper_model="HyperSwap-v3", mask_output=None
    ) -> bool:
        return self.face_swappers.run_hyperswap(
            image, embedding, output, swapper_model, mask_output=mask_output
        )

    def hyperswap_native_mask_ready(self) -> bool:
        return self.face_swappers.hyperswap_native_mask_ready()

    def run_swapper_ghostface_batched(
        self, images, embedding, output, swapper_model: str = "GhostFace-v2"
    ) -> bool:
        return self.face_swappers.run_swapper_ghostface_batched(
            images, embedding, output, swapper_model
        )

    def run_hyperswap_batched(
        self,
        images,
        embedding,
        output,
        swapper_model: str = "HyperSwap-v3",
        mask_output=None,
    ) -> bool:
        return self.face_swappers.run_hyperswap_batched(
            images, embedding, output, swapper_model, mask_output=mask_output
        )

    def run_blendswap(self, target_rgb_256, source_rgb_112, output):
        self.face_swappers.run_blendswap(target_rgb_256, source_rgb_112, output)

    def run_uniface(self, target_norm_256, source_rgb_256, output):
        self.face_swappers.run_uniface(target_norm_256, source_rgb_256, output)

    def calc_rehiface_source_latent(self, source_embedding):
        return self.face_swappers.calc_rehiface_source_latent(source_embedding)

    def calc_crossface_simswap_latent(self, source_embedding):
        return self.face_swappers.calc_crossface_simswap_latent(source_embedding)

    def run_rehiface(self, image, embedding, output):
        self.face_swappers.run_rehiface(image, embedding, output)

    def calc_swapper_latent_cscs(self, source_embedding):
        return self.face_swappers.calc_swapper_latent_cscs(source_embedding)

    def run_swapper_cscs(self, image, embedding, output):
        self.face_swappers.run_swapper_cscs(image, embedding, output)

    def run_occluder(self, image, output):
        self.face_masks.run_occluder(image, output)

    def classify_face_gender(
        self,
        img_chw,
        bbox=None,
        kps_5=None,
        track_id: int = -1,
    ):
        """InsightFace GenderAge → ``(gender|None, confidence)`` with ``gender`` in female/male."""
        return self.face_attributes.classify_face_gender(
            img_chw, bbox=bbox, kps_5=kps_5, track_id=track_id
        )

    def classify_faces_gender(self, img_chw, faces):
        """Batched GenderAge → list of ``(gender|None, confidence)`` aligned with ``faces``."""
        return self.face_attributes.classify_faces_gender(img_chw, faces)

    def clear_gender_track_cache(self) -> None:
        self.face_attributes.clear_track_cache()

    def run_dfl_xseg(self, image, output):
        self.face_masks.run_dfl_xseg(image, output)

    def run_faceparser(self, image, output):
        self.face_masks.run_faceparser(image, output)

    def run_CLIPs(self, img, CLIPText, CLIPAmount):
        return self.face_masks.run_CLIPs(img, CLIPText, CLIPAmount)

    def lp_motion_extractor(self, img, face_editor_type="Human-Face", **kwargs) -> dict:
        return self.face_editors.lp_motion_extractor(img, face_editor_type, **kwargs)

    def lp_appearance_feature_extractor(self, img, face_editor_type="Human-Face"):
        return self.face_editors.lp_appearance_feature_extractor(img, face_editor_type)

    def lp_retarget_eye(
        self,
        kp_source: torch.Tensor,
        eye_close_ratio: torch.Tensor,
        face_editor_type="Human-Face",
    ) -> torch.Tensor:
        return self.face_editors.lp_retarget_eye(
            kp_source, eye_close_ratio, face_editor_type
        )

    def lp_retarget_lip(
        self,
        kp_source: torch.Tensor,
        lip_close_ratio: torch.Tensor,
        face_editor_type="Human-Face",
    ) -> torch.Tensor:
        return self.face_editors.lp_retarget_lip(
            kp_source, lip_close_ratio, face_editor_type
        )

    def lp_stitch(
        self,
        kp_source: torch.Tensor,
        kp_driving: torch.Tensor,
        face_editor_type="Human-Face",
    ) -> torch.Tensor:
        return self.face_editors.lp_stitch(kp_source, kp_driving, face_editor_type)

    def lp_stitching(
        self,
        kp_source: torch.Tensor,
        kp_driving: torch.Tensor,
        face_editor_type="Human-Face",
    ) -> torch.Tensor:
        return self.face_editors.lp_stitching(kp_source, kp_driving, face_editor_type)

    def lp_warp_decode(
        self,
        feature_3d: torch.Tensor,
        kp_source: torch.Tensor,
        kp_driving: torch.Tensor,
        face_editor_type="Human-Face",
    ) -> torch.Tensor:
        return self.face_editors.lp_warp_decode(
            feature_3d, kp_source, kp_driving, face_editor_type
        )

    def findCosineDistance(self, vector1, vector2):
        vector1 = vector1.ravel()
        vector2 = vector2.ravel()
        cos_dist = 1 - np.dot(vector1, vector2) / (
            np.linalg.norm(vector1) * np.linalg.norm(vector2)
        )  # 2..0
        return 100 - cos_dist * 50

    def apply_facerestorer(
        self,
        swapped_face_upscaled,
        restorer_det_type,
        restorer_type,
        restorer_blend,
        fidelity_weight,
        detect_score,
        target_kps,
        slot_id: int = 1,
        dmd_landmarks_68_crop: Optional[np.ndarray] = None,
        osdface_timestep: int = 399,
        osdface_latent_strength: float = 1.0,
        blend_dst: Optional[np.ndarray] = None,
    ):
        return self.face_restorers.apply_facerestorer(
            swapped_face_upscaled,
            restorer_det_type,
            restorer_type,
            restorer_blend,
            fidelity_weight,
            detect_score,
            target_kps,
            slot_id=slot_id,
            dmd_landmarks_68_crop=dmd_landmarks_68_crop,
            osdface_timestep=osdface_timestep,
            osdface_latent_strength=osdface_latent_strength,
            blend_dst=blend_dst,
        )

    def try_apply_facerestorer_batched_original_stack(
        self,
        swaps_bchw_0_255: torch.Tensor,
        restorer_effective_type: str,
        fidelity_weight: float,
    ) -> Optional[torch.Tensor]:
        return self.face_restorers.try_apply_facerestorer_batched_original_stack(
            swaps_bchw_0_255,
            restorer_effective_type,
            fidelity_weight,
        )

    def apply_occlusion(
        self, img, amount, parameters=None, original_face_512=None, yaw_deg=None
    ):
        return self.face_masks.apply_occlusion(
            img,
            amount,
            parameters=parameters,
            original_face_512=original_face_512,
            yaw_deg=yaw_deg,
        )

    def apply_dfl_xseg(
        self, img, amount, mouth, parameters, inner_mouth_mask, yaw_deg=None
    ):
        return self.face_masks.apply_dfl_xseg(
            img, amount, mouth, parameters, inner_mouth_mask, yaw_deg=yaw_deg
        )

    def process_masks_and_masks(
        self, swap_restorecalc, original_face_512, parameters, control
    ):
        return self.face_masks.process_masks_and_masks(
            swap_restorecalc, original_face_512, parameters, control
        )

    def apply_face_makeup(self, img, parameters):
        return self.face_editors.apply_face_makeup(img, parameters)

    def restore_mouth(
        self,
        img_orig,
        img_swap,
        kpss_orig,
        blend_alpha=0.5,
        feather_radius=10,
        size_factor=0.5,
        radius_factor_x=1.0,
        radius_factor_y=1.0,
        x_offset=0,
        y_offset=0,
    ):
        return self.face_masks.restore_mouth(
            img_orig,
            img_swap,
            kpss_orig,
            blend_alpha,
            feather_radius,
            size_factor,
            radius_factor_x,
            radius_factor_y,
            x_offset,
            y_offset,
        )

    def restore_eyes(
        self,
        img_orig,
        img_swap,
        kpss_orig,
        blend_alpha=0.5,
        feather_radius=10,
        size_factor=3.5,
        radius_factor_x=1.0,
        radius_factor_y=1.0,
        x_offset=0,
        y_offset=0,
        eye_spacing_offset=0,
    ):
        return self.face_masks.restore_eyes(
            img_orig,
            img_swap,
            kpss_orig,
            blend_alpha,
            feather_radius,
            size_factor,
            radius_factor_x,
            radius_factor_y,
            x_offset,
            y_offset,
            eye_spacing_offset,
        )

    def apply_fake_diff(
        self,
        swapped_face,
        original_face,
        lower_limit_thresh,
        lower_value,
        upper_thresh,
        upper_value,
        middle_value,
        parameters,
    ):
        return self.face_masks.apply_fake_diff(
            swapped_face,
            original_face,
            lower_limit_thresh,
            lower_value,
            upper_thresh,
            upper_value,
            middle_value,
            parameters,
        )

    def run_onnx(self, image, output, model_key):
        return self.face_masks.run_onnx(image, output, model_key)

    def apply_perceptual_diff_onnx(
        self,
        swapped_face,
        original_face,
        swap_mask,
        lower_limit_thresh,
        lower_value,
        upper_thresh,
        upper_value,
        middle_value,
        feature_layer,
        ExcludeVGGMaskEnableToggle,
    ):
        return self.face_masks.apply_perceptual_diff_onnx(
            swapped_face,
            original_face,
            swap_mask,
            lower_limit_thresh,
            lower_value,
            upper_thresh,
            upper_value,
            middle_value,
            feature_layer,
            ExcludeVGGMaskEnableToggle,
        )

    @staticmethod
    def extract_into_tensor_torch(
        a: torch.Tensor, t: torch.Tensor, x_shape: tuple
    ) -> torch.Tensor:
        if t.ndim == 0:
            t = t.unsqueeze(0)
        b = t.shape[0]
        out = torch.gather(a, 0, t.long())
        return out.reshape(b, *((1,) * (len(x_shape) - 1)))

    def apply_denoiser_unet(
        self,
        image_cxhxw_uint8: torch.Tensor,
        reference_kv_map: Dict | None,
        use_reference_exclusive_path: bool,
        denoiser_mode: str = "Single Step (Fast)",
        denoiser_single_step_t: int = 1,
        denoiser_ddim_steps: int = 20,
        denoiser_cfg_scale: float = 1.0,
        denoiser_ddim_eta: float = 0.0,
        base_seed: int = 220,
        latent_sharpening_strength: float = 0.0,
        color_mask: torch.Tensor | None = None,
        coarse_grain_reduction: float = 0.0,
        micro_grain_strength: float = 0.0,
        enable_color_match: bool = True,
    ) -> torch.Tensor:
        """
        Runs the Diffusion-based Denoiser/Restorer (ReF-LDM).
        Supports 'Single Step' (Fast) and 'Full Restore' (DDIM or DPM++ 2M) modes.
        Also handles pixel sharpening and histogram matching for color consistency.
        Features NaN-safe DDIM scheduling and post-VAE hot-pixel neutralization.
        """
        # --- CONFIGURATION ---
        ENABLE_PIXEL_SHARPENING = latent_sharpening_strength > 0.0
        PIXEL_SHARPEN_STRENGTH = latent_sharpening_strength

        ENABLE_COLOR_MATCH = bool(enable_color_match)
        COARSE_GRAIN_LAMBDA = max(0.0, min(1.0, float(coarse_grain_reduction)))
        MICRO_GRAIN_STRENGTH = max(0.0, min(1.0, float(micro_grain_strength)))

        # P2-04: enable debug output via env var: set VISOMASTER_DEBUG_DENOISER=1
        DEBUG_DENOISER = os.environ.get("VISOMASTER_DEBUG_DENOISER", "0") == "1"
        unet_model_name = self.main_window.fixed_unet_model_name
        vae_encoder_name = "RefLDMVAEEncoder"
        vae_decoder_name = "RefLDMVAEDecoder"

        if DEBUG_DENOISER:
            print(
                f"\n--- Denoiser Pass Start: Mode='{denoiser_mode}', CFG Scale={denoiser_cfg_scale}, "
                f"CoarseReduction={COARSE_GRAIN_LAMBDA}, MicroGrain={MICRO_GRAIN_STRENGTH} ---"
            )
            ModelsProcessor.print_tensor_stats(
                image_cxhxw_uint8, "Initial input image_cxhxw_uint8", DEBUG_DENOISER
            )

        with self.model_lock:
            self.ensure_denoiser_models_loaded()
            unet_session = self.get_onnx_session(unet_model_name)
            vae_enc_session = self.get_onnx_session(vae_encoder_name)
            vae_dec_session = self.get_onnx_session(vae_decoder_name)

            if not (unet_session and vae_enc_session and vae_dec_session):
                return image_cxhxw_uint8

        kv_tensor_map_for_this_run: Dict[str, Dict[str, torch.Tensor]] | None = None
        if reference_kv_map:
            try:
                # The cache in ref_ldm_kv_embedding is already on GPU and read-only in this path.
                # Cloning every layer on every DDIM step adds avoidable GPU churn.
                kv_tensor_map_for_this_run = {
                    layer: {
                        "k": tens_dict["k"],
                        "v": tens_dict["v"],
                    }
                    for layer, tens_dict in reference_kv_map.items()
                    if tens_dict
                    and isinstance(tens_dict.get("k"), torch.Tensor)
                    and isinstance(tens_dict.get("v"), torch.Tensor)
                }
            except Exception as e:
                print(f"[ERROR] Denoiser: Error deep copying K/V map: {e}. Skipping.")
                return image_cxhxw_uint8

        if (
            denoiser_mode in ("Full Restore (DDIM)", "Full Restore (DPM++ 2M)")
            and use_reference_exclusive_path
            and not kv_tensor_map_for_this_run
        ):
            print(
                "[ERROR] Denoiser (Full Restore): Reference K/V tensor file selected for use, but K/V map is empty. Skipping."
            )
            return image_cxhxw_uint8
        if (
            denoiser_mode == "Single Step (Fast)"
            and use_reference_exclusive_path
            and not kv_tensor_map_for_this_run
        ):
            print(
                "[ERROR] Denoiser (Single Step): Reference K/V tensor file selected for use, but K/V map is empty. Skipping."
            )
            return image_cxhxw_uint8

        target_proc_dim = 512
        _, h_input, w_input = image_cxhxw_uint8.shape
        if h_input != target_proc_dim or w_input != target_proc_dim:
            # OPTIMIZED: Functional resize avoids slow class instantiation
            image_to_process_cxhxw_uint8 = v2.functional.resize(
                image_cxhxw_uint8,
                [target_proc_dim, target_proc_dim],
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=True,
            )
        else:
            image_to_process_cxhxw_uint8 = image_cxhxw_uint8

        h_proc, w_proc = (
            image_to_process_cxhxw_uint8.shape[1],
            image_to_process_cxhxw_uint8.shape[2],
        )

        image_srgb_float_minus1_1 = (image_to_process_cxhxw_uint8.float() / 127.5) - 1.0
        image_srgb_float_minus1_1_batched = image_srgb_float_minus1_1.unsqueeze(
            0
        ).contiguous()

        latent_h, latent_w = h_proc // 8, w_proc // 8
        encoded_latent_direct_vae_out_bchw = torch.empty(
            (1, 8, latent_h, latent_w), dtype=torch.float32, device=self.device
        ).contiguous()

        self.face_restorers.run_vae_encoder(
            image_srgb_float_minus1_1_batched, encoded_latent_direct_vae_out_bchw
        )

        lq_latent_x0_scaled_for_unet = (
            encoded_latent_direct_vae_out_bchw * self.vae_scale_factor
        )
        # MP-16: del encoded latent buffer and input image float as soon as done
        del encoded_latent_direct_vae_out_bchw
        del image_srgb_float_minus1_1_batched
        final_denoised_latent_x0_scaled = None

        # OPTIMISATION PCIe : non_blocking=True
        is_ref_flag_tensor_for_unet = (
            torch.tensor([use_reference_exclusive_path], dtype=torch.bool)
            .to(self.device, non_blocking=True)
            .contiguous()
        )

        actual_use_exclusive_path_tensor_for_unet = (
            torch.tensor([use_reference_exclusive_path], dtype=torch.bool)
            .to(self.device, non_blocking=True)
            .contiguous()
        )

        rng = torch.Generator(device=self.device)
        rng.manual_seed(base_seed)

        # --- PROCESS: Single Step ---
        if denoiser_mode == "Single Step (Fast)":
            rng.manual_seed(base_seed + denoiser_single_step_t)
            noise_sample = torch.randn(
                lq_latent_x0_scaled_for_unet.shape,
                device=self.device,
                dtype=lq_latent_x0_scaled_for_unet.dtype,
                generator=rng,
            )

            current_t_idx = min(
                max(0, denoiser_single_step_t), len(self.alphas_cumprod_np) - 1
            )
            alpha_t_bar_val = self.alphas_cumprod_np[current_t_idx]

            # OPTIMISATION PCIe
            sqrt_alpha_bar_t_torch = torch.sqrt(
                torch.tensor(alpha_t_bar_val, dtype=torch.float32).to(
                    self.device, non_blocking=True
                )
            )
            sqrt_one_minus_alpha_bar_t_torch = torch.sqrt(
                1.0
                - torch.tensor(alpha_t_bar_val, dtype=torch.float32).to(
                    self.device, non_blocking=True
                )
            )

            xt_noisy_scaled_8_channel = (
                lq_latent_x0_scaled_for_unet * sqrt_alpha_bar_t_torch
                + noise_sample * sqrt_one_minus_alpha_bar_t_torch
            )
            unet_input_16_channel = torch.cat(
                (xt_noisy_scaled_8_channel, lq_latent_x0_scaled_for_unet), dim=1
            )

            # OPTIMISATION PCIe
            timesteps_tensor_unet = torch.tensor([current_t_idx], dtype=torch.int64).to(
                self.device, non_blocking=True
            )

            predicted_noise_from_unet = torch.empty(
                (1, 8, latent_h, latent_w), dtype=torch.float32, device=self.device
            ).contiguous()

            # CUDA Stream Sync: Ensure all non-blocking PCIe transfers are complete
            # before ONNX/TensorRT execution begins to prevent race conditions.
            if torch.cuda.is_available():
                cuda_sync.blocking_stream_sync()

            self.face_restorers.run_ref_ldm_unet(
                x_noisy_plus_lq_latent=unet_input_16_channel,
                timesteps_tensor=timesteps_tensor_unet,
                is_ref_flag_tensor=is_ref_flag_tensor_for_unet,
                use_reference_exclusive_path_globally_tensor=actual_use_exclusive_path_tensor_for_unet,
                kv_tensor_map=kv_tensor_map_for_this_run,
                output_unet_tensor=predicted_noise_from_unet,
            )
            predicted_noise_from_unet = torch.nan_to_num(
                predicted_noise_from_unet, nan=0.0, posinf=3.5, neginf=-3.5
            )
            raw_estimated_x0 = (
                xt_noisy_scaled_8_channel
                - sqrt_one_minus_alpha_bar_t_torch * predicted_noise_from_unet
            ) / sqrt_alpha_bar_t_torch
            raw_estimated_x0 = torch.nan_to_num(
                raw_estimated_x0, nan=0.0, posinf=3.5, neginf=-3.5
            )
            if COARSE_GRAIN_LAMBDA > 0.0:
                latent_delta = raw_estimated_x0 - lq_latent_x0_scaled_for_unet
                clamped_delta = torch.clamp(latent_delta, -2.5, 2.5)
                effective_delta = torch.lerp(
                    latent_delta, clamped_delta, COARSE_GRAIN_LAMBDA
                )
                final_denoised_latent_x0_scaled = (
                    lq_latent_x0_scaled_for_unet + effective_delta
                )
            else:
                final_denoised_latent_x0_scaled = raw_estimated_x0

        # --- PROCESS: Full Restore (DDIM / DPM++ 2M) ---
        elif denoiser_mode in ("Full Restore (DDIM)", "Full Restore (DPM++ 2M)"):
            num_ddpm_timesteps = self.alphas_cumprod_np.shape[0]

            dpm_coefficients = None
            if denoiser_mode == "Full Restore (DPM++ 2M)":
                _ddim_raw_ddpm_timesteps_np = ModelsProcessor.make_dpm_timesteps(
                    denoiser_ddim_steps, self.alphas_cumprod_np
                )
                dpm_coefficients = ModelsProcessor.make_dpm2m_coefficients(
                    _ddim_raw_ddpm_timesteps_np, self.alphas_cumprod_np
                )
            else:
                _ddim_cache_key = (denoiser_ddim_steps, denoiser_ddim_eta)
                with self._ddim_cache_lock:
                    if _ddim_cache_key in self._ddim_schedule_cache:
                        self._ddim_schedule_cache.move_to_end(_ddim_cache_key)
                    else:
                        _ddim_raw_np = ModelsProcessor.make_ddim_timesteps(
                            ddim_discr_method="uniform",
                            num_ddim_timesteps=denoiser_ddim_steps,
                            num_ddpm_timesteps=num_ddpm_timesteps,
                            verbose=DEBUG_DENOISER,
                        )
                        _sig_np, _alp_np, _alp_prev_np = (
                            ModelsProcessor.make_ddim_sampling_parameters(
                                alphacums=self.alphas_cumprod_np,
                                ddim_timesteps=_ddim_raw_np,
                                eta=denoiser_ddim_eta,
                                verbose=DEBUG_DENOISER,
                            )
                        )
                        _ddim_sigmas = torch.from_numpy(_sig_np).float().to(self.device)
                        _ddim_alphas = torch.from_numpy(_alp_np).float().to(self.device)
                        _ddim_alphas_prev = (
                            torch.from_numpy(_alp_prev_np).float().to(self.device)
                        )
                        _ddim_sqrt_1m = torch.sqrt(torch.clamp(1.0 - _ddim_alphas, min=0.0))
                        if len(self._ddim_schedule_cache) >= self._DDIM_CACHE_MAX:
                            self._ddim_schedule_cache.popitem(last=False)
                        self._ddim_schedule_cache[_ddim_cache_key] = (
                            _ddim_raw_np,
                            _ddim_sigmas,
                            _ddim_alphas,
                            _ddim_alphas_prev,
                            _ddim_sqrt_1m,
                        )

                    (
                        _ddim_raw_ddpm_timesteps_np,
                        ddim_sigmas,
                        ddim_alphas,
                        ddim_alphas_prev,
                        ddim_sqrt_one_minus_alphas,
                    ) = self._ddim_schedule_cache[_ddim_cache_key]

            current_latent_xt_scaled = torch.randn(
                lq_latent_x0_scaled_for_unet.shape,
                device=self.device,
                dtype=lq_latent_x0_scaled_for_unet.dtype,
                generator=rng,
            )
            if COARSE_GRAIN_LAMBDA > 0.0:
                init_step_idx = int(np.flip(_ddim_raw_ddpm_timesteps_np)[0])
                init_alpha_val = float(self.alphas_cumprod_np[init_step_idx])
                init_sqrt_a = float(init_alpha_val) ** 0.5
                init_sqrt_one_minus_a = (1.0 - init_alpha_val) ** 0.5
                sdedit_init = (
                    lq_latent_x0_scaled_for_unet * init_sqrt_a
                    + current_latent_xt_scaled * init_sqrt_one_minus_a
                )
                current_latent_xt_scaled = torch.lerp(
                    current_latent_xt_scaled, sdedit_init, COARSE_GRAIN_LAMBDA
                )
            time_range_ddpm_indices = np.flip(_ddim_raw_ddpm_timesteps_np).copy()
            total_steps = len(time_range_ddpm_indices)

            latent_shape = lq_latent_x0_scaled_for_unet.shape
            e_t_cond = torch.empty(
                latent_shape, dtype=torch.float32, device=self.device
            )
            unet_input_cond = torch.empty(
                (
                    latent_shape[0],
                    latent_shape[1] * 2,
                    latent_shape[2],
                    latent_shape[3],
                ),
                dtype=torch.float32,
                device=self.device,
            )
            pred_x0_scaled_current_step = torch.empty_like(lq_latent_x0_scaled_for_unet)

            if denoiser_cfg_scale != 1.0:
                e_t_uncond = torch.empty(
                    latent_shape, dtype=torch.float32, device=self.device
                )
                unet_input_uncond = torch.empty_like(unet_input_cond)
                false_tensor_for_unet = torch.tensor(
                    [False], dtype=torch.bool, device=self.device
                ).contiguous()
            else:
                e_t_uncond = None
                unet_input_uncond = None
                false_tensor_for_unet = None

            prev_pred_x0: torch.Tensor | None = None
            for i, step_ddpm_idx in enumerate(time_range_ddpm_indices):
                index_for_schedules = total_steps - 1 - i

                ts_unet = torch.full(
                    (1,), step_ddpm_idx, device=self.device, dtype=torch.int64
                )

                unet_input_cond[:, : latent_shape[1]] = current_latent_xt_scaled
                unet_input_cond[:, latent_shape[1] :] = lq_latent_x0_scaled_for_unet

                if torch.cuda.is_available():
                    cuda_sync.blocking_stream_sync()

                self.face_restorers.run_ref_ldm_unet(
                    x_noisy_plus_lq_latent=unet_input_cond,
                    timesteps_tensor=ts_unet,
                    is_ref_flag_tensor=is_ref_flag_tensor_for_unet,
                    use_reference_exclusive_path_globally_tensor=actual_use_exclusive_path_tensor_for_unet,
                    kv_tensor_map=kv_tensor_map_for_this_run,
                    output_unet_tensor=e_t_cond,
                )
                e_t = e_t_cond

                if denoiser_cfg_scale != 1.0:
                    assert (
                        e_t_uncond is not None
                        and unet_input_uncond is not None
                        and false_tensor_for_unet is not None
                    )
                    unet_input_uncond[:, : latent_shape[1]] = current_latent_xt_scaled
                    unet_input_uncond[:, latent_shape[1] :] = (
                        lq_latent_x0_scaled_for_unet
                    )

                    if torch.cuda.is_available():
                        cuda_sync.blocking_stream_sync()

                    self.face_restorers.run_ref_ldm_unet(
                        x_noisy_plus_lq_latent=unet_input_uncond,
                        timesteps_tensor=ts_unet,
                        is_ref_flag_tensor=is_ref_flag_tensor_for_unet,
                        use_reference_exclusive_path_globally_tensor=false_tensor_for_unet,
                        kv_tensor_map=None,
                        output_unet_tensor=e_t_uncond,
                    )
                    e_t = e_t_uncond + denoiser_cfg_scale * (e_t_cond - e_t_uncond)

                e_t = torch.nan_to_num(e_t, nan=0.0, posinf=3.5, neginf=-3.5)

                if dpm_coefficients is not None:
                    alpha_i, sigma_i, sigma_ratio, coeff_x0, inv_2r = dpm_coefficients[
                        i
                    ]
                    # A new tensor each step: prev_pred_x0 still needs the last one.
                    pred_x0_scaled_current_step = torch.nan_to_num(
                        (current_latent_xt_scaled - sigma_i * e_t) / alpha_i,
                        nan=0.0,
                        posinf=2.8,
                        neginf=-2.8,
                    ).clamp_(-2.8, 2.8)
                    if i < total_steps - 1:
                        x0_estimate = pred_x0_scaled_current_step
                        if prev_pred_x0 is not None and inv_2r > 0.0:
                            x0_estimate = (
                                x0_estimate + inv_2r * (x0_estimate - prev_pred_x0)
                            ).clamp_(-2.8, 2.8)
                        current_latent_xt_scaled = (
                            sigma_ratio * current_latent_xt_scaled
                            + coeff_x0 * x0_estimate
                        )
                        prev_pred_x0 = pred_x0_scaled_current_step
                    continue

                schedule_idx_tensor = torch.tensor(
                    [index_for_schedules], device=self.device, dtype=torch.long
                )

                a_t = ModelsProcessor.extract_into_tensor_torch(
                    ddim_alphas,
                    schedule_idx_tensor,
                    current_latent_xt_scaled.shape,
                )
                a_prev = ModelsProcessor.extract_into_tensor_torch(
                    ddim_alphas_prev,
                    schedule_idx_tensor,
                    current_latent_xt_scaled.shape,
                )
                sigma_t = ModelsProcessor.extract_into_tensor_torch(
                    ddim_sigmas,
                    schedule_idx_tensor,
                    current_latent_xt_scaled.shape,
                )
                sqrt_one_minus_a_t = ModelsProcessor.extract_into_tensor_torch(
                    ddim_sqrt_one_minus_alphas,
                    schedule_idx_tensor,
                    current_latent_xt_scaled.shape,
                )

                pred_x0_scaled_current_step.copy_(
                    (current_latent_xt_scaled - sqrt_one_minus_a_t * e_t)
                    / torch.sqrt(a_t).clamp(min=1e-8)
                )

                dir_xt = (
                    torch.sqrt(torch.clamp(1.0 - a_prev - sigma_t**2, min=1e-8)) * e_t
                )
                noise_ddim = sigma_t * torch.randn(
                    current_latent_xt_scaled.shape,
                    device=self.device,
                    dtype=current_latent_xt_scaled.dtype,
                    generator=rng,
                )
                current_latent_xt_scaled = (
                    torch.sqrt(a_prev) * pred_x0_scaled_current_step
                    + dir_xt
                    + noise_ddim
                )

            if COARSE_GRAIN_LAMBDA > 0.0:
                latent_delta_ddim = (
                    pred_x0_scaled_current_step - lq_latent_x0_scaled_for_unet
                )
                clamped_delta_ddim = torch.clamp(latent_delta_ddim, -2.2, 2.2)
                effective_delta_ddim = torch.lerp(
                    latent_delta_ddim, clamped_delta_ddim, COARSE_GRAIN_LAMBDA
                )
                final_denoised_latent_x0_scaled = (
                    lq_latent_x0_scaled_for_unet + effective_delta_ddim
                )
            else:
                final_denoised_latent_x0_scaled = pred_x0_scaled_current_step
        else:
            print(
                f"[ERROR] Denoiser: Unknown mode '{denoiser_mode}'. Skipping denoiser pass."
            )
            return image_cxhxw_uint8

        if final_denoised_latent_x0_scaled is None:
            return image_cxhxw_uint8

        latent_for_vae_decoder = final_denoised_latent_x0_scaled / self.vae_scale_factor
        # MP-16: del denoised latent once VAE decoder input is computed
        del final_denoised_latent_x0_scaled
        decoded_image_normalized_bchw = torch.empty(
            (1, 3, h_proc, w_proc), dtype=torch.float32, device=self.device
        ).contiguous()

        self.face_restorers.run_vae_decoder(
            latent_for_vae_decoder, decoded_image_normalized_bchw
        )
        # MP-16: del VAE decoder input latent after use
        del latent_for_vae_decoder

        decoded_image_normalized_bchw = torch.nan_to_num(
            decoded_image_normalized_bchw, nan=0.0, posinf=1.0, neginf=-1.0
        )

        decoded_image_soft_clamped_bchw = torch.tanh(decoded_image_normalized_bchw)
        # MP-16: del raw decoder output after soft-clamping
        del decoded_image_normalized_bchw
        image_after_postproc_float_0_1 = (
            decoded_image_soft_clamped_bchw.squeeze(0) + 1.0
        ) / 2.0
        image_after_postproc_float_0_1 = torch.clamp(
            image_after_postproc_float_0_1, 0.0, 1.0
        )

        # --- IMPROVEMENT B: Color Matching (DFL Orig - LAB Reinhard) ---
        # Applied before sharpening so that histogram normalisation does not
        # undo the local-contrast enhancement added by the unsharp mask.
        if ENABLE_COLOR_MATCH:
            ref_tensor = image_to_process_cxhxw_uint8
            res_tensor = image_after_postproc_float_0_1 * 255.0

            if color_mask is not None:
                mask = color_mask.clone()
                if mask.dim() == 2:
                    mask = mask.unsqueeze(0)
                if mask.shape[-1] != ref_tensor.shape[-1]:
                    mask = v2.functional.resize(
                        mask,
                        [ref_tensor.shape[-2], ref_tensor.shape[-1]],
                        antialias=True,
                    ).squeeze(0)
                else:
                    mask = mask.squeeze(0)
            else:
                mask = (ref_tensor.sum(dim=0) > 0).float()

            try:
                matched_result = faceutil.histogram_matching_DFL_Orig(
                    ref_tensor,
                    res_tensor,
                    mask,
                    100,  # Blend strength 100%
                )

                image_after_postproc_float_0_1 = matched_result / 255.0

            except Exception as e:
                print(f"[WARN] Color matching failed: {e}")
        # --- END IMPROVEMENT B ---

        # --- IMPROVEMENT A: Pixel Sharpening (Unsharp Mask) ---
        # Applied after colour matching so the histogram normalisation does not
        # cancel out the local edge-contrast boost from the unsharp mask.
        if ENABLE_PIXEL_SHARPENING:
            # OPTIMIZED: Functional gaussian blur avoids class instantiation
            blurred = v2.functional.gaussian_blur(
                image_after_postproc_float_0_1.unsqueeze(0), [5, 5], [1.0, 1.0]
            ).squeeze(0)
            raw_detail = image_after_postproc_float_0_1 - blurred
            if COARSE_GRAIN_LAMBDA > 0.0:
                coring_gate = torch.clamp(
                    (torch.abs(raw_detail) - 0.015) / 0.035, 0.0, 1.0
                )
                gated_detail = raw_detail * coring_gate
                detail = torch.lerp(raw_detail, gated_detail, COARSE_GRAIN_LAMBDA)
            else:
                detail = raw_detail
            image_after_postproc_float_0_1 = (
                image_after_postproc_float_0_1 + detail * PIXEL_SHARPEN_STRENGTH
            )
            image_after_postproc_float_0_1 = image_after_postproc_float_0_1.clamp(
                0.0, 1.0
            )
        # --- END IMPROVEMENT A ---

        if MICRO_GRAIN_STRENGTH > 0.0:
            grain_noise = torch.randn(
                (1, h_proc, w_proc),
                device=self.device,
                dtype=torch.float32,
                generator=rng,
            )
            grain_shaped = v2.functional.gaussian_blur(
                grain_noise.unsqueeze(0), [3, 3], [0.6, 0.6]
            ).squeeze(0)
            luma = image_after_postproc_float_0_1.mean(dim=0, keepdim=True)
            luma_gate = torch.clamp((luma - 0.08) / 0.25, 0.0, 1.0) * torch.clamp(
                (0.92 - luma) / 0.25, 0.0, 1.0
            )
            grain_delta = grain_shaped * (MICRO_GRAIN_STRENGTH * 0.08) * luma_gate
            if color_mask is not None:
                g_mask = color_mask.clone()
                if g_mask.dim() == 2:
                    g_mask = g_mask.unsqueeze(0)
                if g_mask.shape[-2:] != (h_proc, w_proc):
                    g_mask = v2.functional.resize(
                        g_mask, [h_proc, w_proc], antialias=True
                    )
                grain_delta = grain_delta * g_mask.clamp(0.0, 1.0)
            image_after_postproc_float_0_1 = (
                image_after_postproc_float_0_1 + grain_delta
            ).clamp(0.0, 1.0)

        final_image_uint8 = (image_after_postproc_float_0_1 * 255.0).byte()

        if h_proc != h_input or w_proc != w_input:
            # OPTIMIZED: Functional resize avoids slow class instantiation
            output_image_cxhxw_uint8 = v2.functional.resize(
                final_image_uint8,
                [h_input, w_input],
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=True,
            )
        else:
            output_image_cxhxw_uint8 = final_image_uint8

        # VRAM Leak Prevention: Explicitly delete the massive cloned K/V map
        # and other large tensors to free GPU memory before the GC cycle.
        if kv_tensor_map_for_this_run is not None:
            del kv_tensor_map_for_this_run

        del image_after_postproc_float_0_1
        del final_image_uint8

        return output_image_cxhxw_uint8
