from app.helpers import nvidia_framegen
from app.ui.widgets.actions import control_actions
from app.ui.widgets.actions import graphics_view_actions
from app.ui.widgets.actions import pipeline_profile_actions as pprofile_settings
import cv2
from typing import Any

_PIPELINE_PROFILE_ACTIVE_OPTIONS = (
    pprofile_settings.PIPELINE_PROFILE_DISPLAY_MODE_OVERLAY,
    pprofile_settings.PIPELINE_PROFILE_DISPLAY_MODE_DOCK,
    pprofile_settings.PIPELINE_PROFILE_DISPLAY_MODE_BOTH,
)

# nvidia-vfx is optional: offer its method only where it can run.
_NVIDIA_FRAMEGEN_OPTION = (
    (nvidia_framegen.NVIDIA_FRAMEGEN_METHOD,) if nvidia_framegen.is_available() else ()
)

_NVIDIA_INPUT_UPSCALE_CONTROL: dict[str, Any] = (
    {
        "GlobalInputResizeNvidiaToggle": {
            "level": 2,
            "label": "Upscale Small Videos with NVIDIA AI",
            "default": False,
            "parentToggle": "GlobalInputResizeToggle",
            "requiredToggleValue": True,
            "help": "When the video is smaller than Input Resolution Target, enlarge it with NVIDIA Video Super Resolution instead of plain interpolation: sharper background, hair and clothes, and fewer compression artifacts. Swapped faces barely change when a face restorer is on. Videos that are already that size or larger are not affected. Needs an RTX GPU.",
            "exec_function": control_actions.handle_input_resize_nvidia_toggle,
            "exec_function_args": ["GlobalInputResizeNvidiaToggle"],
        }
    }
    if nvidia_framegen.is_available()
    else {}
)

EXPERIMENTAL_SETTINGS_CONTROL_KEYS = frozenset(
    {
        "ActivateexperimentalsettingsEnableToggle",
        "AnalyseImageEnableToggle",
        "get_cropped_face_kpsTypeSelection",
        "original_face_128_384TypeSelection",
        "original_face_512TypeSelection",
        "UntransformTypeSelection",
        "ScalebackFrameTypeSelection",
        "expression_faceeditor_t256TypeSelection",
        "expression_faceeditor_backTypeSelection",
        "block_shiftTypeSelection",
        "AntialiasTypeSelection",
    }
)
REMOVED_SETTINGS_CONTROL_KEYS = frozenset(
    {
        "CommandLineDebugEnableToggle",
        "DilatationTypeSelection",
        *EXPERIMENTAL_SETTINGS_CONTROL_KEYS,
    }
)

SETTINGS_LAYOUT_DATA: Any = {  # noqa: F811
    "Face Detailer": {
        "FaceDetailerEnableToggle": {
            "level": 1,
            "label": "Enable Face Detailer",
            "default": False,
            "exec_function": control_actions.handle_face_detailer_change,
            "exec_function_args": ["FaceDetailerEnableToggle"],
            "help": "Post-pass that re-detects small faces on the finished frame, magnifies them onto a large canvas, restores them, and stitches them back. Improves faces that are tiny in the source video.",
        },
        "FaceDetailerRestorerTypeSelection": {
            "level": 2,
            "label": "Detailer Restorer",
            "options": [
                "GFPGAN-v1.4",
                "GFPGAN-1024",
                "CodeFormer",
                "GPEN-256",
                "GPEN-512",
                "GPEN-1024",
                "GPEN-2048",
                "RestoreFormer++",
                "VQFR-v2",
                "OSDFace",
            ],
            "default": "GPEN-1024",
            "exec_function": control_actions.handle_face_detailer_change,
            "exec_function_args": ["FaceDetailerRestorerTypeSelection"],
            "parentToggle": "FaceDetailerEnableToggle",
            "requiredToggleValue": True,
            "help": "Model used to restore each small face. Choosing a different model from Restorer 1 or 2 can increase VRAM use.",
        },
        "FaceDetailerMinFaceSizeSlider": {
            "level": 2,
            "label": "Min Face Height (px)",
            "min_value": "8",
            "max_value": "512",
            "default": "24",
            "step": 1,
            "parentToggle": "FaceDetailerEnableToggle",
            "requiredToggleValue": True,
            "help": "Faces smaller than this (source pixels) are skipped - usually too degraded to recover.",
        },
        "FaceDetailerMaxFaceSizeSlider": {
            "level": 2,
            "label": "Max Face Height (px)",
            "min_value": "16",
            "max_value": "1024",
            "default": "128",
            "step": 1,
            "parentToggle": "FaceDetailerEnableToggle",
            "requiredToggleValue": True,
            "help": "Faces larger than this (source pixels) are skipped - they already have enough detail.",
        },
        "FaceDetailerCropFactorDecimalSlider": {
            "level": 2,
            "label": "Crop Factor",
            "min_value": "1.2",
            "max_value": "5.0",
            "default": "2.5",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceDetailerEnableToggle",
            "requiredToggleValue": True,
            "help": "Context crop side as a multiple of face height. Larger gives the restorer more context; only the face region is pasted back.",
        },
        "FaceDetailerCanvasSizeSlider": {
            "level": 2,
            "label": "Canvas Size",
            "min_value": "256",
            "max_value": "1536",
            "default": "768",
            "step": 32,
            "parentToggle": "FaceDetailerEnableToggle",
            "requiredToggleValue": True,
            "help": "Resolution of the context canvas before face alignment. Higher values cost more time per face and do not change the model's native resolution.",
        },
        "FaceDetailerBlendSlider": {
            "level": 2,
            "label": "Detailer Blend",
            "min_value": "0",
            "max_value": "100",
            "default": "100",
            "step": 1,
            "parentToggle": "FaceDetailerEnableToggle",
            "requiredToggleValue": True,
            "help": "Blend of the refined face over the original crop. Lower values preserve more of the original pixels.",
        },
        "FaceDetailerFeatherSlider": {
            "level": 2,
            "label": "Mask Feather (px)",
            "min_value": "0",
            "max_value": "64",
            "default": "12",
            "step": 1,
            "parentToggle": "FaceDetailerEnableToggle",
            "requiredToggleValue": True,
            "help": "Feather width of the paste mask, in source pixels. Scales with magnification so the blend width stays constant.",
        },
        "FaceDetailerMaskDilationSlider": {
            "level": 2,
            "label": "Mask Dilation (px)",
            "min_value": "0",
            "max_value": "64",
            "default": "10",
            "step": 1,
            "parentToggle": "FaceDetailerEnableToggle",
            "requiredToggleValue": True,
            "help": "Grows the face mask before feathering so the blend lands in hair/background rather than on the face edge.",
        },
        "FaceDetailerMaxFacesSlider": {
            "level": 2,
            "label": "Max Faces Per Frame",
            "min_value": "1",
            "max_value": "16",
            "default": "4",
            "step": 1,
            "parentToggle": "FaceDetailerEnableToggle",
            "requiredToggleValue": True,
            "help": "Upper limit of faces refined per frame (smallest first).",
        },
        "FaceDetailerDetectScoreSlider": {
            "level": 2,
            "label": "Detect Score",
            "min_value": "10",
            "max_value": "100",
            "default": "50",
            "step": 1,
            "parentToggle": "FaceDetailerEnableToggle",
            "requiredToggleValue": True,
            "help": "Detection confidence floor for the detailer's own detection pass.",
        },
        "FaceDetailerFidelityDecimalSlider": {
            "level": 2,
            "label": "Fidelity Weight",
            "min_value": "0.0",
            "max_value": "1.0",
            "default": "0.9",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceDetailerEnableToggle",
            "requiredToggleValue": True,
            "help": "Fidelity weight for CodeFormer / VQFR-v2 when selected as the detailer restorer.",
        },
        "FaceDetailerColorMatchToggle": {
            "level": 2,
            "label": "Color Match",
            "default": True,
            "parentToggle": "FaceDetailerEnableToggle",
            "requiredToggleValue": True,
            "help": "Match the refined face's brightness/color to the region it replaces so it does not read as pasted on.",
        },
        "FaceDetailerOSDFaceTimestepSlider": {
            "level": 2,
            "label": "OSDFace Timestep",
            "min_value": "0",
            "max_value": "999",
            "default": "399",
            "step": 1,
            "parentToggle": "FaceDetailerEnableToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceDetailerRestorerTypeSelection",
            "requiredSelectionValue": "OSDFace",
            "help": "One-step diffusion timestep when OSDFace is the detailer restorer.",
        },
        "FaceDetailerOSDFaceLatentStrengthDecimalSlider": {
            "level": 2,
            "label": "OSDFace Latent Strength",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "1.00",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "FaceDetailerEnableToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceDetailerRestorerTypeSelection",
            "requiredSelectionValue": "OSDFace",
            "help": "Latent strength when OSDFace is the detailer restorer.",
        },
    },
    "Appearance": {
        "ThemeSelection": {
            "level": 1,
            "label": "Theme",
            "options": [
                "Glass Studio",
                "True-Dark",
                "OLED-Black",
                "Windows11-Dark",
                "Dark",
                "Dark-Blue",
                "Light",
                "Solarized-Dark",
                "Solarized-Light",
                "Dracula",
                "Nord",
                "Gruvbox",
                "Monokai",
            ],
            "default": "Glass Studio",
            "help": "Select the theme to be used",
            "exec_function": control_actions.change_theme,
            "exec_function_args": [],
        }
    },
    "General": {
        "ProvidersPrioritySelection": {
            "level": 1,
            "label": "Providers Priority",
            "options": ["CUDA", "TensorRT", "TensorRT-Engine", "CPU"],
            "default": "TensorRT",
            "help": "Execution providers: try TensorRT vs Custom and measure with VISIOMASTER_PERF_BUNDLE=1. FP16/mixed precision: profile with ORT or Nsight before changing builds. Engine cache: set VISIOMASTER_LOG_TRT_CACHE=1 on load to print cache-hit lines.",
            "exec_function": control_actions.change_execution_provider,
            "exec_function_args": [],
        },
        "TrtDynamicBatchTuningToggle": {
            "developer": True,
            "level": 1,
            "label": "Tune TensorRT dynamic batch profiles (ORT TensorRT EP)",
            "default": False,
            "help": "When on, the sliders below set min/opt/max **batch** axes for ORT TensorRT dynamic shape profiles "
            "(Inswapper128 / GhostFace / HyperSwap, ArcFace from ONNX, LivePortrait motion & stitch). "
            "When off, use environment variables VISIOMASTER_TRT_MAX_BATCH_* / OPT_* only. "
            "**Reload** affected ONNX models (or restart) after changing values so engines rebuild.",
        },
        "TrtMaxBatchSwapSlider": {
            "developer": True,
            "level": 2,
            "label": "TRT max batch: swap (Inswapper / Ghost / Hyper)",
            "min_value": "1",
            "max_value": "32",
            "default": "16",
            "step": 1,
            "parentToggle": "TrtDynamicBatchTuningToggle",
            "requiredToggleValue": True,
            "help": "Upper bound for batched swap tiles. Lower → faster TRT builds and less VRAM; raise if you routinely process many faces per frame.",
        },
        "TrtOptBatchSwapSlider": {
            "developer": True,
            "level": 2,
            "label": "TRT opt batch: swap",
            "min_value": "1",
            "max_value": "32",
            "default": "4",
            "step": 1,
            "parentToggle": "TrtDynamicBatchTuningToggle",
            "requiredToggleValue": True,
            "help": "TensorRT ‘optimization’ batch for swap models; must be ≤ max. Typical: 2–4 for few faces, up to max for heavy multi-face.",
        },
        "TrtMaxBatchArcfaceSlider": {
            "developer": True,
            "level": 2,
            "label": "TRT max batch: ArcFace (Inswapper128ArcFace)",
            "min_value": "1",
            "max_value": "32",
            "default": "16",
            "step": 1,
            "parentToggle": "TrtDynamicBatchTuningToggle",
            "requiredToggleValue": True,
            "help": "Max batch for ArcFace ONNX when TRT profiles are inferred from the graph.",
        },
        "TrtOptBatchArcfaceSlider": {
            "developer": True,
            "level": 2,
            "label": "TRT opt batch: ArcFace",
            "min_value": "1",
            "max_value": "32",
            "default": "8",
            "step": 1,
            "parentToggle": "TrtDynamicBatchTuningToggle",
            "requiredToggleValue": True,
            "help": "Optimization batch for ArcFace; must be ≤ max batch.",
        },
        "TrtMaxBatchLpMotionSlider": {
            "developer": True,
            "level": 2,
            "label": "TRT max batch: LivePortrait motion (img)",
            "min_value": "1",
            "max_value": "8",
            "default": "8",
            "step": 1,
            "parentToggle": "TrtDynamicBatchTuningToggle",
            "requiredToggleValue": True,
            "help": "Capped at 8 to match the Python batch cap for motion extraction.",
        },
        "TrtOptBatchLpMotionSlider": {
            "developer": True,
            "level": 2,
            "label": "TRT opt batch: LivePortrait motion",
            "min_value": "1",
            "max_value": "8",
            "default": "2",
            "step": 1,
            "parentToggle": "TrtDynamicBatchTuningToggle",
            "requiredToggleValue": True,
            "help": "Must be ≤ max motion batch.",
        },
        "TrtMaxBatchLpStitchSlider": {
            "developer": True,
            "level": 2,
            "label": "TRT max batch: LivePortrait stitch / eye / lip",
            "min_value": "1",
            "max_value": "16",
            "default": "12",
            "step": 1,
            "parentToggle": "TrtDynamicBatchTuningToggle",
            "requiredToggleValue": True,
            "help": "Batch axis for LP stitching inputs (concatenated keypoint features).",
        },
        "TrtOptBatchLpStitchSlider": {
            "developer": True,
            "level": 2,
            "label": "TRT opt batch: LivePortrait stitch",
            "min_value": "1",
            "max_value": "16",
            "default": "4",
            "step": 1,
            "parentToggle": "TrtDynamicBatchTuningToggle",
            "requiredToggleValue": True,
            "help": "Must be ≤ max stitch batch.",
        },
        "KeepControlsToggle": {
            "level": 1,
            "label": "Keep Controls Active",
            "default": False,
            "help": "Keep the controls active during recording.",
            "exec_function": control_actions.on_keep_controls_active_toggle,
            "exec_function_args": [],
        },
        "TrackMarkersToggle": {
            "level": 1,
            "label": "Track Markers on Video Seek",
            "default": False,
            "help": "Update parameters and controls when seeking the video to reflect the options status for it's position.",
        },
        "GlobalInputResizeToggle": {
            "level": 1,
            "label": "Resize Input Source (Performance/Output)",
            "default": False,
            "help": "Rescales the input video/image BEFORE processing (downscale for performance or upscale with quality-oriented interpolation). For video downscale, FFmpeg scales during decode so native-resolution frames never enter Python. Sets the pipeline output resolution to the selected size.",
        },
        "GlobalInputResizeSizeSelection": {
            "level": 2,
            "label": "Input Resolution Target",
            "options": [
                "240p",
                "360p",
                "480p",
                "540p",
                "720p",
                "1080p",
                "1440p",
                "2160p",
            ],
            "default": "720p",
            "parentToggle": "GlobalInputResizeToggle",
            "requiredToggleValue": True,
            "help": "Target height in lines (240p–2160p). The aspect ratio is preserved.",
        },
        **_NVIDIA_INPUT_UPSCALE_CONTROL,
        "RecordOutputDecoupleResizeToggle": {
            "level": 2,
            "label": "Record output at different resolution (preview vs file)",
            "default": False,
            "parentToggle": "GlobalInputResizeToggle",
            "requiredToggleValue": True,
            "help": "When on, preview and AI still use Input Resolution Target above; each encoded frame is "
            "resized (Lanczos) to Record output resolution before FFmpeg. Improves preview FPS while keeping "
            "a higher-resolution file. Virtual camera and on-screen preview stay at preview resolution.",
        },
        "RecordOutputResizeSizeSelection": {
            "level": 3,
            "label": "Record output resolution (height)",
            "options": [
                "240p",
                "360p",
                "480p",
                "540p",
                "720p",
                "1080p",
                "1440p",
                "2160p",
            ],
            "default": "1080p",
            "parentToggle": "RecordOutputDecoupleResizeToggle",
            "requiredToggleValue": True,
            "help": "Target height in lines for the recorded MP4 (aspect ratio matches the pipeline frame). "
            "Typically set higher than Input Resolution Target (e.g. preview 540p, record 1080p).",
        },
        "PerformancePresetSelection": {
            "level": 1,
            "label": "Performance preset (video)",
            "options": [
                "Custom (no preset)",
                "High FPS — 720p input, interval 3, det 416, Inswapper 128",
                "Multi-face @ 720p — ArcFace cap + match boost",
                "Single face @ 1080p — quality",
                "Balanced — 1080p resize, interval 2",
                "Light — 540p, interval 4, tight ArcFace",
                "Webcam / baja latencia — 480p, det 1, Inswapper 128, ArcFace mínimo",
            ],
            "default": "Custom (no preset)",
            "help": "Applies a coordinated bundle (resize, detection interval, detector side, ArcFace/lazy/cap, "
            "match boost, optional Inswapper 128). Does not change swapper model choice except the High FPS "
            "preset. Use VISIOMASTER_PERF_BUNDLE=1 to measure impact.",
            "exec_function": control_actions.apply_performance_preset_selection,
            "exec_function_args": [],
        },
        "PipelineProfileDisplayModeSelection": {
            "developer": True,
            "level": 1,
            "label": "Pipeline profile (timing)",
            "options": list(pprofile_settings.PIPELINE_PROFILE_DISPLAY_MODES),
            "default": pprofile_settings.PIPELINE_PROFILE_DISPLAY_MODE_OFF,
            "help": "Where to show per-stage timings (feeder + worker). Preview overlay draws on the video; "
            "dock opens a side panel (good for long tables). Either or both collects the same data. "
            "On stop, prints [PIPELINE-PROFILE-SESSION] to the console. Optional: "
            "VISIOMASTER_PIPELINE_PROFILE_CSV=file.csv; VISIOMASTER_PERF_STAGES=1; VISIOMASTER_PIPELINE_METRICS=1; "
            "VISIOMASTER_ORT_PER_SESSION_LOCK=1 (experimental). Inswapper128: VISIOMASTER_INSWAPPER_ORT_BATCH; "
            "plane multi-face prefetch + primary restorer: VISIOMASTER_RESTORER_ORT_BATCH.",
            "exec_function": graphics_view_actions.on_pipeline_profile_display_mode_changed,
            "exec_function_args": [],
        },
        "PipelineProfileAggregationSelection": {
            "developer": True,
            "level": 2,
            "label": "Profile aggregation",
            "options": ["EMA", "Window"],
            "default": "EMA",
            "parentSelection": "PipelineProfileDisplayModeSelection",
            "requiredSelectionIn": _PIPELINE_PROFILE_ACTIVE_OPTIONS,
            "help": "EMA: exponential moving average per stage. Window: mean of the last N frames.",
        },
        "PipelineProfileWindowFramesSlider": {
            "developer": True,
            "level": 2,
            "label": "Profile window (frames)",
            "min_value": "5",
            "max_value": "120",
            "default": "30",
            "step": 1,
            "parentSelection": "PipelineProfileDisplayModeSelection",
            "requiredSelectionIn": _PIPELINE_PROFILE_ACTIVE_OPTIONS,
            "help": "Number of frames for Window mode; also bounds history for EMA updates.",
        },
        "PipelineProfileEmaAlphaDecimalSlider": {
            "developer": True,
            "level": 2,
            "label": "EMA alpha",
            "min_value": "0.05",
            "max_value": "0.95",
            "default": "0.25",
            "step": 0.05,
            "decimals": 2,
            "parentSelection": "PipelineProfileDisplayModeSelection",
            "requiredSelectionIn": _PIPELINE_PROFILE_ACTIVE_OPTIONS,
            "help": "Smoothing factor for EMA (higher = react faster to changes).",
        },
        "PipelineProfileGpuSyncToggle": {
            "developer": True,
            "level": 2,
            "label": "CUDA sync between stages (accurate, slower)",
            "default": False,
            "parentSelection": "PipelineProfileDisplayModeSelection",
            "requiredSelectionIn": _PIPELINE_PROFILE_ACTIVE_OPTIONS,
            "help": "Call cuda.synchronize() at each stage mark for faithful GPU times; reduces preview FPS.",
        },
        "PipelineProfileOverlayGlobalMeanColumnToggle": {
            "developer": True,
            "level": 2,
            "label": "Profile table: single column (mean across workers)",
            "default": False,
            "parentSelection": "PipelineProfileDisplayModeSelection",
            "requiredSelectionIn": _PIPELINE_PROFILE_ACTIVE_OPTIONS,
            "help": "Show Stage | Mean only — same values as the old Avg column, without one column per "
            "worker thread. Easier to read when using several threads; per-thread detail is hidden.",
            "exec_function": graphics_view_actions.on_pipeline_profile_global_mean_column_toggle,
            "exec_function_args": [],
        },
        "ArcFaceBatchInferenceToggle": {
            "hidden": True,
            "level": 1,
            "label": "Batch ArcFace (2+ faces, Inswapper128 path)",
            "default": True,
            "help": "When several faces need embeddings on the same frame, run one batched ORT call "
            "(Inswapper128ArcFace + Opal/Pearl, non-Custom). Falls back per-face if batch fails.",
        },
        "PerformanceSceneCutArcFaceRefreshEnableToggle": {
            "hidden": True,
            "level": 1,
            "label": "Scene cut → force fresh ArcFace (1 frame)",
            "default": True,
            "help": "If the downscaled luminance histogram jumps, skip lazy track reuse once so "
            "embeddings refresh after hard cuts.",
        },
        "PerformanceSceneCutHistogramDiffDecimalSlider": {
            "hidden": True,
            "level": 2,
            "label": "Scene cut histogram L1 threshold",
            "min_value": "0.1",
            "max_value": "0.9",
            "default": "0.35",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "PerformanceSceneCutArcFaceRefreshEnableToggle",
            "requiredToggleValue": True,
            "help": "Higher = fewer false scene cuts; lower = more refreshes.",
        },
        "ModelWarmupOnLoadToggle": {
            "hidden": True,
            "level": 1,
            "label": "Warm up model after load (1 dummy inference)",
            "default": True,
            "help": "Runs a minimal TensorRT/ONNX bind after a successful load to reduce first-frame hitch.",
        },
    },
    "Advanced (performance and memory)": {
        "nThreadsSlider": {
            "level": 1,
            "label": "Number of Threads",
            "min_value": "1",
            "max_value": "30",
            "default": "4",
            "step": 1,
            "help": "Worker pool threads for playback/recording (face pipeline). If the profile overlay shows the frame queue pegged with 1 thread, try 2; more threads can raise GPU contention—compare session summaries on stop.",
            "exec_function": control_actions.change_threads_number,
            "exec_function_args": [],
        },
        "PipelineSeparateCudaStreamsToggle": {
            "level": 1,
            "label": "Separate CUDA streams (feeder vs workers)",
            "default": False,
            "help": "Use dedicated CUDA streams for feeder detection and worker inference to improve "
            "GPU overlap on some drivers. If unstable, turn off. For Nsight: set VISIOMASTER_NVTX=1.",
        },
        "PipelineInflightBufferMultiplierSlider": {
            "level": 1,
            "label": "Inflight buffer (× preroll)",
            "min_value": "2",
            "max_value": "24",
            "default": "4",
            "step": 1,
            "help": "Frame queue max ≈ preroll × this value (preroll scales with worker threads). "
            "Higher = more overlap between feeder and workers if RAM allows; lower = less latency/RAM.",
        },
        "FrameWorkerDelayDecimalSlider": {
            "level": 1,
            "label": "Frame Worker Delay",
            "min_value": "0.0",
            "max_value": "3.0",
            "default": "0.2",
            "step": 0.1,
            "decimals": 1,
            "help": "Delay in seconds before AI processing when seeking in video. Prevents GPU overload and stuttering.",
        },
        "GpuPrimaryDeviceSelection": {
            "level": 1,
            "label": "GPU device",
            "default": 0,
            "help": "CUDA device used for TensorRT/CUDA providers, model cache paths, and the full processing pipeline.",
        },
        "DetectorInternalSizeSelection": {
            "level": 1,
            "label": "Detector internal size",
            "options": [
                "512",
                "416",
                "384",
                "320",
                "256",
                "224",
                "192",
                "160",
                "128",
            ],
            "default": "512",
            "help": "Shown only when the selected detector accepts a variable letterbox (dynamic ONNX). Yolo/Yunet/Yolo VR180 use 640×640 in code; fixed-shape RetinaFace/SCRFD use the model’s compiled side — the control is hidden and the value is set automatically.",
        },
        "PerformanceFastDetectEnableToggle": {
            "level": 1,
            "hidden": True,
            "label": "Performance: cap detector internal size",
            "default": False,
            "help": "When enabled, the detector letterbox side is the minimum of your "
            "'Detector internal size' and the cap below. Faster feeder / detection; "
            "small or distant faces may be missed or less stable.",
        },
        "PerformanceFastDetectCapSideSelection": {
            "level": 2,
            "hidden": True,
            "label": "Fast-detect max side (px)",
            "options": ["416", "384", "320", "256"],
            "default": "384",
            "parentToggle": "PerformanceFastDetectEnableToggle",
            "requiredToggleValue": True,
            "help": "Upper bound for detector input side when the cap above is enabled.",
        },
        "PerformanceDetectTrackRoiEnableToggle": {
            "level": 1,
            "label": "Detection: track-guided ROI on skip frames",
            "default": False,
            "help": "When Face Detection Interval > 1 and ByteTrack ids exist, run RetinaFace on a "
            "padded crop around the last bbox instead of the full frame on skip frames. Full-frame "
            "detection still runs on interval boundaries.",
        },
        "PerformanceDetectTrackRoiPadPercentSlider": {
            "level": 2,
            "label": "Track ROI pad (% of max(w,h))",
            "min_value": "20",
            "max_value": "120",
            "default": "55",
            "step": 5,
            "parentToggle": "PerformanceDetectTrackRoiEnableToggle",
            "requiredToggleValue": True,
            "help": "Padding around the union of previous-frame track boxes before clamping to image.",
        },
        "PerformanceRecognitionMaxArcFacePerFrameSlider": {
            "level": 1,
            "label": "Performance: max ArcFace runs per frame (0 = all)",
            "min_value": "0",
            "max_value": "16",
            "default": "0",
            "step": 1,
            "help": "After geometry cache and lazy track reuse, at most this many faces still "
            "missing an embedding get a new ArcFace this frame (largest boxes first). 0 = no limit. "
            "If a face is skipped but ByteTrack has a prior embedding, that stale embedding is "
            "reused so swap can still run.",
        },
        "PerformanceRecognitionLazyArcFaceIntervalSlider": {
            "level": 1,
            "label": "Performance: min frames between real ArcFace (track), 1=off",
            "min_value": "1",
            "max_value": "15",
            "default": "1",
            "step": 1,
            "help": "When >1 and ByteTrack IDs exist, after geometry cache misses reuse the last "
            "embedding for the same track without running ArcFace until this many frames have "
            "passed since the last *new* ArcFace for that track. Saves GPU when faces move enough "
            "to miss IoU/kps thresholds; risk of wrong target match on fast cuts or identity "
            "changes. Without tracking (no ids), this path does not apply.",
        },
        "PerformanceArcFaceCenterBiasSlider": {
            "level": 1,
            "label": "ArcFace cap: center bias (0–100)",
            "min_value": "0",
            "max_value": "100",
            "default": "0",
            "step": 5,
            "help": "When max ArcFace/frame limits which faces run, boost priority for faces near "
            "the frame center (0 = area only).",
        },
        "PerformanceArcFaceMatchedTrackBoostSlider": {
            "level": 1,
            "label": "ArcFace cap: boost recently matched tracks (0–100)",
            "min_value": "0",
            "max_value": "100",
            "default": "0",
            "step": 5,
            "help": "When a ByteTrack id had a swap/edit match within the “matched track memory” "
            "window below, multiply its priority score by (1 + this/100) so it is less likely to "
            "lose a slot when max ArcFace/frame is tight. 0 = off.",
        },
        "PerformanceRecognitionMatchedTrackMemorySlider": {
            "level": 1,
            "label": "Matched-track memory (frames)",
            "min_value": "8",
            "max_value": "180",
            "default": "48",
            "step": 4,
            "help": "How long a track stays “recently matched” for cap boost and for matched-only "
            "ArcFace stride (below). Larger = stickier priority / reuse; cuts or new faces fall out "
            "naturally after this many frames without a new match note.",
        },
        "PerformanceMatchedTrackArcfaceStrideSlider": {
            "level": 1,
            "label": "Matched tracks: min frames between real ArcFace",
            "min_value": "1",
            "max_value": "12",
            "default": "1",
            "step": 1,
            "help": "1 = off. For ByteTrack ids that matched a target within matched-track memory, "
            "reuse the last embedding without ArcFace until this many frames have passed since the "
            "last *fresh* ArcFace (same idea as global lazy track, but only for faces you are already "
            "swapping). Geometry cache and scene-cut refresh still apply first.",
        },
        "PerformanceRecognitionEmbeddingsFp16Toggle": {
            "level": 1,
            "label": "Store recognition embeddings as FP16 in RAM",
            "default": False,
            "help": "Reduces CPU cache footprint; values promoted to FP32 before ArcFace-related math.",
        },
        "PerformanceSwapperAutoresHysteresisEnableToggle": {
            "level": 1,
            "label": "Swapper auto-res: hysteresis (Inswapper128)",
            "default": False,
            "help": "When auto input resolution is on, avoid flickering 128↔512 by requiring extra "
            "scale/motion margin before changing resolution (per ByteTrack id).",
        },
        "PerformanceSwapperAutoresMotionEmaDecimalSlider": {
            "level": 2,
            "label": "Hysteresis motion EMA alpha",
            "min_value": "0.05",
            "max_value": "0.95",
            "default": "0.35",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "PerformanceSwapperAutoresHysteresisEnableToggle",
            "requiredToggleValue": True,
            "help": "Tunes the scale deadband when downgrading auto-res tier: lower alpha = wider margin "
            "(stick to the previous resolution longer); higher alpha = tighter margin (react sooner).",
        },
        "ModelUnloadGraceSecondsSlider": {
            "level": 1,
            "label": "Unload unused models after (seconds, 0=immediate)",
            "min_value": "0",
            "max_value": "600",
            "default": "60",
            "step": 15,
            "help": "When a model is no longer selected/needed, keep it in VRAM for this many "
            "seconds before unloading. Reloading or using it again cancels the timer. "
            "Pending retires flush early if VRAM headroom is low, or immediately on Clear GPU / "
            "provider switch. Ignored when Keep models alive is on.",
        },
        "ModelEvictIdleMinutesSlider": {
            "level": 1,
            "label": "Unload idle ONNX models after (minutes, 0=off)",
            "min_value": "0",
            "max_value": "120",
            "default": "0",
            "step": 5,
            "help": "Periodic check: models not used for this many minutes may be unloaded unless "
            "Keep models alive is on. Does not unload the active swapper mid-playback. "
            "Runs after the unused-model grace period above.",
        },
        "KeepModelsAliveToggle": {
            "level": 1,
            "label": "Keep Loaded Models in Memory",
            "default": False,
            "help": "Stops the models from automatically unloading when changing settings, only with CLEAR GPU button. "
            "Also disables the unused-model grace timer and idle eviction.",
        },
        "AccurateAudioVideoSyncToggle": {
            "level": 1,
            "label": "Accurate Audio-Video Sync",
            "default": False,
            "help": "Start live preview audio and video from the preceding video keyframe. This improves audio/video sync after seeking, but playback can begin before the requested frame. Recording always starts at the requested frame.",
        },
        "VideoPlaybackAudioSyncPreviewToggle": {
            "level": 1,
            "label": "Sync preview to live audio",
            "default": False,
            "help": "Preview only: when Live Sound is on, drive the preview timeline from "
            "the same wall-clock origin as ffplay (container fps × playback speed), so video "
            "stays aligned with what you hear. If swap/decode lags, the feeder catches up in "
            "several small seeks (smoother than one big jump). Disable for classic metronome "
            "pacing. No effect without Live Sound or while recording.",
        },
        "VideoPlaybackAudioSyncMinLagSlider": {
            "level": 2,
            "label": "Audio sync — min lag (frames)",
            "min_value": "2",
            "max_value": "60",
            "default": "8",
            "parentToggle": "VideoPlaybackAudioSyncPreviewToggle",
            "requiredToggleValue": True,
            "step": 1,
            "help": "Start catch-up only when preview is at least this many frames behind the "
            "audio timeline. Higher = fewer seeks, more risk of visible desync before action.",
        },
        "VideoPlaybackAudioSyncCatchupSlicesSlider": {
            "level": 2,
            "label": "Audio sync — spread lag over (steps)",
            "min_value": "2",
            "max_value": "15",
            "default": "5",
            "parentToggle": "VideoPlaybackAudioSyncPreviewToggle",
            "requiredToggleValue": True,
            "step": 1,
            "help": "Roughly how many seeks to close each lag gap (larger = smaller steps per seek, smoother).",
        },
        "VideoPlaybackAudioSyncMaxStepSlider": {
            "level": 2,
            "label": "Audio sync — max frames per seek",
            "min_value": "2",
            "max_value": "90",
            "default": "12",
            "parentToggle": "VideoPlaybackAudioSyncPreviewToggle",
            "requiredToggleValue": True,
            "step": 1,
            "help": "Cap on how many frames one catch-up seek may skip. Lower = gentler; very low may "
            "struggle if the pipeline is much slower than realtime.",
        },
        "VideoPlaybackAudioSyncMinSeekIntervalDecimalSlider": {
            "level": 2,
            "label": "Audio sync — min seek interval (s)",
            "min_value": "0.01",
            "max_value": "0.30",
            "default": "0.04",
            "step": 0.01,
            "decimals": 2,
            "parentToggle": "VideoPlaybackAudioSyncPreviewToggle",
            "requiredToggleValue": True,
            "help": "Minimum time between catch-up seeks. Higher reduces seek thrashing; lower reacts faster.",
        },
        "DilatationTypeSelection": {
            "level": 1,
            "label": "Mask Dilatation Type",
            "options": ["conv", "pool", "iter_pool"],
            "default": "conv",
            "help": "Max_Pool2d is faster but conv2d is more precise (especially on higher dilatation values)",
        },
        "MaxDFMModelsSlider": {
            "level": 1,
            "label": "Maximum DFM Models to use",
            "min_value": "1",
            "max_value": "5",
            "default": "1",
            "step": 1,
            "help": "Set the maximum number of DFM Models to keep in memory at a time. Set this based on your GPU's VRAM",
        },
    },
    "Output Settings": {
        "OutputToTargetLocationToggle": {
            "level": 1,
            "label": "Output to Target Location",
            "default": False,
            "help": "Save processed output next to the current target media instead of the global output folder.",
        },
        "PreserveOutputDirectoryStructureToggle": {
            "level": 1,
            "label": "Preserve Source Directory Structure",
            "default": False,
            "help": "When loading targets from a folder recursively, mirror each target's parent subfolder path inside the output folder.",
        },
        "ClusterOutputBySourceToggle": {
            "level": 1,
            "label": "Cluster Output by Source Name",
            "default": False,
            "help": "Save processed output into a subfolder named after the selected merged embedding.",
        },
    },
    "Video Playback Settings": {
        "PyNvVideoCodecDecodeToggle": {
            "hidden": True,
            "level": 1,
            "label": "Hardware GPU Video Decoding",
            "default": True,
            "help": (
                "Decode videos on the GPU with NVIDIA NVDEC (optional PyNvVideoCodec package). "
                "Much faster decoding and seeking, especially for AV1 and 4K/8K files, "
                "and BT.709 colour conversion. Falls back to OpenCV CPU decoding automatically "
                "when PyNvVideoCodec is not installed or the GPU/format is unsupported. "
                "Turn off to force OpenCV."
            ),
            "exec_function": control_actions.handle_pynv_decode_toggle,
            "exec_function_args": [],
        },
        "HdVideoColorsToggle": {
            "level": 1,
            "label": "Correct SDR Video Colors",
            "default": True,
            "help": "Only for the videos that the graphics card cannot read, like H.264 in MKV: read them in HD or 4K with their real colors. "
            "Off, they are read with the colors of SD videos: reds, greens and skin are slightly shifted, in the preview and in the recording. "
            "Off can be slightly faster with 4K videos and few options on. No effect on SD videos, HDR videos and images.",
            "exec_function": control_actions.handle_correct_colors_toggle,
            "exec_function_args": [],
        },
        "VideoPlaybackCustomFpsToggle": {
            "level": 1,
            "label": "Set Custom Video Playback FPS",
            "default": False,
            "help": "Manually set the FPS used for video playback preview only (does not affect recording output FPS).",
            "exec_function": control_actions.set_video_playback_fps,
            "exec_function_args": [],
        },
        "VideoPlaybackCustomFpsSlider": {
            "level": 2,
            "label": "Video Playback FPS",
            "min_value": "1",
            "max_value": "120",
            "default": "30",
            "parentToggle": "VideoPlaybackCustomFpsToggle",
            "requiredToggleValue": True,
            "step": 1,
            "help": "Set the maximum FPS of the video when playing",
        },
        "PreviewFpsCapEnableToggle": {
            "level": 1,
            "label": "Limit Preview Processing FPS",
            "default": False,
            "help": "Preview only: sample the source with FFmpeg before detection/swap so high-FPS "
            "videos need fewer pipeline runs while keeping normal playback speed and audio pitch. "
            "Takes precedence over custom playback FPS when both are enabled.",
        },
        "PreviewMaxFpsSlider": {
            "level": 2,
            "label": "Maximum Preview Processing FPS",
            "min_value": "1",
            "max_value": "120",
            "default": "30",
            "parentToggle": "PreviewFpsCapEnableToggle",
            "requiredToggleValue": True,
            "step": 1,
            "help": "Maximum number of source samples processed per second during preview. "
            "The timeline and Live Sound remain at the source video's normal speed.",
        },
        "VideoPlaybackBufferingToggle": {
            "level": 1,
            "label": "Playback Buffering",
            "default": False,
            "help": "Activates buffering for smoother video playback.",
        },
        "VideoPlaybackLoopToggle": {
            "level": 1,
            "label": "Playback Loop",
            "default": False,
            "help": "Auto start over when video playing to the end.(Not work for recording)",
        },
        "VideoPlaybackSegmentsToggle": {
            "level": 1,
            "label": "Plays Active Segments Only",
            "default": False,
            "help": "Only plays the active segments of the video, skipping inactive parts.",
        },
        "TheatreModeUsesFullscreenToggle": {
            "level": 1,
            "label": "Theatre Mode Uses Fullscreen",
            "default": False,
            "help": "When enabled, entering Theatre Mode also switches the window to fullscreen and restores the previous window state when Theatre Mode is turned off.",
        },
        "VideoPlaybackBenchSameFrameToggle": {
            "developer": True,
            "level": 1,
            "label": "Benchmark: repeat same frame",
            "default": False,
            "help": "Preview only (not recording): decodes once at the current timeline position, then runs "
            "detect+swap on copies of that frame forever until you stop. Timeline/slider stays on that frame; "
            "internal frame indices advance for buffering. Use with Pipeline profile / VISIOMASTER_PERF_* for "
            "stable GPU benchmarks.",
        },
        "PreviewFrameGenEnableToggle": {
            "level": 1,
            "label": "Frame Interpolation",
            "default": False,
            "help": "Preview and virtual cam only: smoother motion between processed frames. Linear: "
            "decoupled OpenGL crossfade. Neural: decoupled RIFE off the GUI thread. Use “Preview steps per frame” "
            "for smoothness; metronome subdivides so playback speed stays correct. Recording writes only full "
            "processed frames, and interpolation is paused meanwhile. If preview drifts vs Live Sound, try disabling sync.",
            "exec_function": control_actions.handle_preview_frame_interpolation_toggle,
            "exec_function_args": ["PreviewFrameGenEnableToggle"],
        },
        "FrameInterpolationMethodSelection": {
            "level": 2,
            "label": "Interpolation method",
            "options": ["Linear (GPU)", "Neural (ONNX)", *_NVIDIA_FRAMEGEN_OPTION],
            "default": "Linear (GPU)",
            "parentToggle": "PreviewFrameGenEnableToggle",
            "requiredToggleValue": True,
            "help": "Linear (GPU): OpenGL decoupled preview (steps per frame below). Virtual cam off "
            "(needs a CPU frame path). Neural (ONNX): RIFE off the GUI thread with the same step cadence; "
            "GPU-heavy; same preview/virtual-cam scope, not written to recording files. "
            "NVIDIA (RTX 40/50): real in-between frames, several times faster than RIFE; the picture "
            "is shown two video frames later and Live Sound is adjusted to match. Only listed when the optional nvidia-vfx package is installed.",
            "exec_function": control_actions.handle_frame_interpolation_method_change,
            "exec_function_args": ["FrameInterpolationMethodSelection"],
        },
        "PreviewNeuralInterpolationModelSelection": {
            "level": 3,
            "label": "Neural ONNX checkpoint",
            "options": ["RifePreviewInterp", "RifePreviewInterpAlt"],
            "default": "RifePreviewInterp",
            "parentToggle": "PreviewFrameGenEnableToggle",
            "requiredToggleValue": True,
            "parentSelection": "FrameInterpolationMethodSelection",
            "requiredSelectionValue": "Neural (ONNX)",
            "help": "Dos ranuras RIFE (TensorStack): misma arquitectura; la alternativa permite sustituir el archivo en interp/ sin tocar el predeterminado.",
            "exec_function": control_actions.handle_preview_neural_interp_model_change,
            "exec_function_args": ["PreviewNeuralInterpolationModelSelection"],
        },
        "PreviewInterpolationStepsPerFrameSelection": {
            "level": 2,
            "label": "Preview steps per frame",
            "options": ["2", "3", "4", "5", "6"],
            "default": "2",
            "parentToggle": "PreviewFrameGenEnableToggle",
            "requiredToggleValue": True,
            "help": "Single smoothness control for Linear and Neural: display substeps per processed frame "
            "(2–6; capped vs video FPS so total rate stays ≤ ~240 Hz). Linear: more steps = smoother crossfade. "
            "Neural: same cadence; RIFE timestep = 1/steps. Webcam/screen coupled preview uses K = steps − 1.",
            "exec_function": control_actions.handle_preview_interpolation_steps_per_frame_change,
            "exec_function_args": ["PreviewInterpolationStepsPerFrameSelection"],
        },
        "PreviewLinearBlendShaderSelection": {
            "level": 3,
            "label": "Linear blend quality",
            "options": [
                "sRGB mix",
                "Linear (gamma)",
                "Luma-weighted",
                "Edge-aware",
                "Pro (linear + luma + edges)",
            ],
            "default": "sRGB mix",
            "parentToggle": "PreviewFrameGenEnableToggle",
            "requiredToggleValue": True,
            "parentSelection": "FrameInterpolationMethodSelection",
            "requiredSelectionValue": "Linear (GPU)",
            "help": "OpenGL fragment shader path for linear interpolation (video preview). "
            "sRGB mix: direct blend (fastest). Linear (gamma): blend in linear light. "
            "Luma-weighted: re-weight mix by local luminance (reduces some ghosting). "
            "Edge-aware: soften blend weight on strong edges (few extra taps). "
            "Pro: luma-weighted + edge-aware. Neural (RIFE) mode ignores this.",
        },
        "PreviewFsr1EnableToggle": {
            "level": 1,
            "label": "FSR 1 preview (OpenGL)",
            "default": False,
            "help": "AMD FidelityFX Super Resolution 1.x (EASU + RCAS) on the main video preview only. "
            "Off when Virtual Camera is on or when Linear (GPU) frame interpolation is active. "
            "Does not change recording or exported files.",
            "exec_function": control_actions.handle_preview_fsr1_toggle,
            "exec_function_args": ["PreviewFsr1EnableToggle"],
        },
        "PreviewFsr1SharpnessDecimalSlider": {
            "level": 2,
            "label": "FSR1 RCAS sharpness",
            "min_value": "0.00",
            "max_value": "2.00",
            "default": "0.35",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "PreviewFsr1EnableToggle",
            "requiredToggleValue": True,
            "help": "RCAS sharpening strength (0 = very soft, ~0.35 typical, 2 = strong).",
            "exec_function": control_actions.handle_preview_fsr1_sharpness_change,
            "exec_function_args": ["PreviewFsr1SharpnessDecimalSlider"],
        },
        "PreviewFsr1ShadersEnableToggle": {
            "developer": True,
            "level": 2,
            "label": "FSR1: EASU+RCAS shaders",
            "default": True,
            "parentToggle": "PreviewFsr1EnableToggle",
            "requiredToggleValue": True,
            "help": "On: full FSR 1 pipeline (EASU upscale + RCAS sharpen). Off: same OpenGL path but only "
            "a simple texture draw — use to see if problems come from FSR shaders or from viewport/textures/setup.",
            "exec_function": control_actions.handle_preview_fsr1_shaders_toggle,
            "exec_function_args": ["PreviewFsr1ShadersEnableToggle"],
        },
        "PreviewFsr1SourceScalePercentSlider": {
            "level": 2,
            "label": "FSR1 preview source scale (%)",
            "min_value": "25",
            "max_value": "100",
            "default": "100",
            "step": "5",
            "parentToggle": "PreviewFsr1EnableToggle",
            "requiredToggleValue": True,
            "help": "Preview only: scales down the frame sent to FSR before EASU upscales to the on-screen size. "
            "Below 100% the upscale is stronger so the effect is easier to see; 100% is normal (full-res source).",
            "exec_function": control_actions.handle_preview_fsr1_source_scale_change,
            "exec_function_args": ["PreviewFsr1SourceScalePercentSlider"],
        },
        "PreviewNisEnableToggle": {
            "level": 1,
            "label": "NIS preview (OpenGL compute)",
            "default": False,
            "help": "NVIDIA Image Scaling (NVScaler) on the main video preview only. "
            "Requires OpenGL 4.3+ and works best when the preview is larger than the source "
            "(otherwise a simple blit is used). Mutually exclusive with FSR 1 preview. "
            "Does not change recording or exported files.",
            "exec_function": control_actions.handle_preview_nis_toggle,
            "exec_function_args": ["PreviewNisEnableToggle"],
        },
        "PreviewNisSharpnessDecimalSlider": {
            "level": 2,
            "label": "NIS sharpness",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.50",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "PreviewNisEnableToggle",
            "requiredToggleValue": True,
            "help": "NVScaler sharpness (0–1, SDK range; ~0.5 is neutral).",
            "exec_function": control_actions.handle_preview_nis_sharpness_change,
            "exec_function_args": ["PreviewNisSharpnessDecimalSlider"],
        },
        "PreviewNisShadersEnableToggle": {
            "developer": True,
            "level": 2,
            "label": "NIS: NVScaler compute",
            "default": True,
            "parentToggle": "PreviewNisEnableToggle",
            "requiredToggleValue": True,
            "help": "On: NVScaler compute shader (true NIS upscale+sharpen). Off: same viewport path "
            "but only a texture blit — use to test GL setup vs compute.",
            "exec_function": control_actions.handle_preview_nis_shaders_toggle,
            "exec_function_args": ["PreviewNisShadersEnableToggle"],
        },
        "PreviewNisSourceScalePercentSlider": {
            "level": 2,
            "label": "NIS preview source scale (%)",
            "min_value": "25",
            "max_value": "100",
            "default": "100",
            "step": "5",
            "parentToggle": "PreviewNisEnableToggle",
            "requiredToggleValue": True,
            "help": "Preview only: downscale the frame before NIS so upscale is stronger; 100% is normal.",
            "exec_function": control_actions.handle_preview_nis_source_scale_change,
            "exec_function_args": ["PreviewNisSourceScalePercentSlider"],
        },
        "FrameSkipStepSlider": {
            "level": 1,
            "label": "Frame Skip Step",
            "min_value": "1",
            "max_value": "300",
            "default": "30",
            "step": "1",
            "help": "Number of frames to skip when using forward/rewind buttons or the mouse wheel.",
            "exec_function": control_actions.update_video_slider_step,
            "exec_function_args": [],
        },
        "LiveSoundVolumeDecimalSlider": {
            "level": 1,
            "label": "Audio Playback Volume",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "1.00",
            "step": 0.01,
            "decimals": 2,
            "help": "Set the playback audio of the audio, when Live Sound is enabled",
        },
        "LiveSoundDelayDecimalSlider": {
            "level": 1,
            "label": "Audio Start Delay (Seconds)",
            "min_value": "0.00",
            "max_value": "3.00",
            "default": "0.30",
            "step": 0.01,
            "decimals": 2,
            "help": "Set the audio starting delay to adjust for latency.",
        },
        "SliderMouseWheelControlToggle": {
            "level": 1,
            "label": "Enable Mouse Wheel on Parameter Controls",
            "default": False,
            "help": "When enabled, the mouse wheel adjusts parameter sliders and dropdowns on hover.\nWhen disabled, the mouse wheel scrolls the parameter panel instead.\nHold Ctrl to temporarily adjust a hovered slider or dropdown while this is disabled.",
        },
        "SortEmbeddingsAZToggle": {
            "level": 1,
            "label": "Sort A-Z for new Embeddings",
            "default": False,
            "help": "ONLY APPLIES WHEN CREATING NEW EMBEDDINGS. When enabled, new embeddings are sorted alphabetically by name (A-Z).",
            "exec_function": control_actions.handle_sort_embeddings_az_toggle,
            "exec_function_args": [],
        },
        "SkipClearConfirmationToggle": {
            "level": 1,
            "label": "Turn OFF warning messages",
            "default": False,
            "help": "When enabled, clearing all target media, input faces or embeddings will not show confirmation prompts. ⚠ It will also not prompt when DELETING files.",
        },
        "EnableMediaToastToggle": {
            "level": 1,
            "label": "Enable Toast Notifications",
            "default": True,
            "help": "Show toast notifications after saving videos or images.",
        },
        "ToastDurationText": {
            "level": 1,
            "label": "Notification Duration (ms)",
            "default": "2000",
            "width": 60,
            "help": "Duration of toast notifications in milliseconds (1000 = 1 sec.)",
        },
        "AutoLoadTargetFolderToggle": {
            "level": 1,
            "label": "Auto-load Target Folder Files",
            "default": False,
            "help": "Watch the configured Target media folder and automatically add new image/video files to the list.",
            "exec_function": control_actions.handle_auto_load_target_folder_toggle,
            "exec_function_args": [],
        },
        "AutoLoadTargetFolderRecursiveToggle": {
            "level": 2,
            "label": "Include Subfolders",
            "default": False,
            "parentToggle": "AutoLoadTargetFolderToggle",
            "requiredToggleValue": True,
            "help": "When auto-loading the Target Videos folder, also watch and import files from subfolders.",
            "exec_function": control_actions.handle_auto_load_target_folder_recursive_toggle,
            "exec_function_args": [],
        },
        "ShowSeekBarThumbnailsToggle": {
            "level": 1,
            "label": "Show Seek Bar Thumbnails",
            "default": True,
            "help": "Show and generate thumbnails on the video seek bar. Disable to hide them and stop generation.",
            "exec_function": control_actions.handle_seek_bar_thumbnails_toggle,
            "exec_function_args": [],
        },
        "VideoSeekMaxFrameSlider": {
            "level": 1,
            "label": "Max Visible Frames",
            "min_value": "10",
            "max_value": "100",
            "default": "20",
            "step": 1,
            "help": "Maximum number of frames visible in the timeline at Max Zoom level.",
        },
    },
    "Video Recording Settings": {
        "ConfirmBeforeStoppingRecordingToggle": {
            "level": 1,
            "label": "Confirm Before Stopping Recording",
            "default": True,
            "help": "Show a confirmation prompt before manually stopping a recording.",
        },
        "OutputFpsCapEnableToggle": {
            "level": 1,
            "label": "Limit Maximum Output FPS",
            "default": False,
            "help": "When enabled, recording limits output FPS to the configured maximum by sampling frames before processing.",
        },
        "OutputMaxFpsSlider": {
            "level": 2,
            "label": "Maximum Output FPS",
            "min_value": "1",
            "max_value": "120",
            "default": "30",
            "step": 1,
            "parentToggle": "OutputFpsCapEnableToggle",
            "requiredToggleValue": True,
            "help": "Maximum FPS used for recording output when output FPS limiting is enabled.",
        },
        "FrameEnhancerDownToggle": {
            "level": 1,
            "label": "Frame resize to 1920*1080",
            "default": False,
            "help": "Select to resize the video to 1920*1080 (only on 16/9 format)",
        },
        "KeyFrameIntervalSlider": {
            "level": 1,
            "label": "Key Frame Interval (seconds)",
            "min_value": "1",
            "max_value": "10",
            "default": "4",
            "step": 1,
            "help": "Sets the time between two key frames in the recorded video, whatever its frame rate. A key frame is a complete picture, and many video players can only jump from one key frame to the next. "
            "With a lower value, you can move through the recorded video in smaller steps: 1 lets you jump to any second, while 10 only lets you jump every 10 seconds. Lower values also make the recorded file larger.",
        },
        "OpenOutputToggle": {
            "level": 1,
            "label": "Open Output Folder After Recording",
            "default": False,
            "help": "Opens the output folder after recording ends.",
        },
        "PostRecordFrameGenEnableToggle": {
            "level": 1,
            "label": "Post-record frame generation",
            "default": False,
            "help": "After the final file is written, raise its frame rate with a second pass "
            "(method below). Audio is copied and the duration is unchanged. Preview/virtual cam unchanged.",
        },
        "PostRecordFrameGenMethodSelection": {
            "level": 2,
            "label": "Frame-gen method",
            "options": ["FFmpeg minterpolate", "RIFE (GPU)", *_NVIDIA_FRAMEGEN_OPTION],
            "default": "FFmpeg minterpolate",
            "parentToggle": "PostRecordFrameGenEnableToggle",
            "requiredToggleValue": True,
            "help": "FFmpeg minterpolate: motion estimation on the CPU, re-encodes with libx264 and "
            "blocks the app while it runs. RIFE (GPU): neural interpolation with the preview's RIFE "
            "model; similar quality in tests and about 4-6x faster, runs in the background and "
            "replaces the file when done (re-encodes with hevc_nvenc at the recording quality). "
            "Needs about 4-5 GB of free VRAM. NVIDIA (RTX 40/50): like RIFE but faster and sharper, with "
            "1-2 GB of VRAM; only listed when the optional nvidia-vfx package is installed. "
            "Both are skipped for HDR recordings and repeat scene cuts instead of blending them.",
        },
        "PostRecordFrameGenFPSMultSelection": {
            "level": 2,
            "label": "Frame-gen FPS multiplier",
            "options": ["2", "3", "4"],
            "default": "2",
            "parentToggle": "PostRecordFrameGenEnableToggle",
            "requiredToggleValue": True,
            "help": "Target output FPS ≈ source FPS × multiplier (capped at 120). Higher = smoother motion but slower encode.",
        },
        "HDREncodeToggle": {
            "level": 1,
            "label": "HDR Encoding - Use on HDR videos only (CPU)",
            "default": False,
            "help": "Encode the video file in HDR, uses CPU and libx256, slower processing.",
        },
        "FFMpegOptionsToggle": {
            "level": 1,
            "label": "FFMpeg options",
            "default": False,
            "help": "Show FFMpeg options.",
        },
        "FFPresetsSDRSelection": {
            "level": 2,
            "label": "Presets SDR",
            "options": ["p1", "p2", "p3", "p4", "p5", "p6", "p7"],
            "default": "p5",
            "parentToggle": "FFMpegOptionsToggle",
            "requiredToggleValue": True,
            "help": "HEVC_NVENC presets, P1 = faster but lower quality → P7 = slower but better quality. Default = P5.",
        },
        "FFPresetsHDRSelection": {
            "level": 2,
            "label": "Presets HDR",
            "options": [
                "ultrafast",
                "superfast",
                "veryfast",
                "faster",
                "fast",
                "medium",
                "slow",
                "veryslow",
            ],
            "default": "slow",
            "parentToggle": "FFMpegOptionsToggle",
            "requiredToggleValue": True,
            "help": "LIBx265 presets, Ultrafast = faster but lower quality → Veryslow = slower but better quality. Default = Slow.",
        },
        "FFAutoMatchSourceQualityToggle": {
            "level": 2,
            "label": "Auto-set quality from source",
            "default": False,
            "parentToggle": "FFMpegOptionsToggle",
            "requiredToggleValue": True,
            "help": "Estimate source complexity with ffprobe and automatically set Quality from the source metrics for more consistent visual quality across mixed encodes. When enabled, the manual Quality slider is overridden; when disabled, manual Quality is used.",
            "exec_function": control_actions.handle_ff_auto_quality_toggle,
            "exec_function_args": [],
        },
        "FFQualitySlider": {
            "level": 2,
            "label": "Quality",
            "min_value": "0",
            "max_value": "51",
            "default": "18",
            "step": 1,
            "parentToggle": "FFMpegOptionsToggle",
            "requiredToggleValue": True,
            "help": "Constant quality slider, lower values = better quality but less encoding (bigger files). Default = 18.",
        },
        "FFSpatialAQToggle": {
            "level": 2,
            "label": "Spatial AQ",
            "default": False,
            "parentToggle": "FFMpegOptionsToggle",
            "requiredToggleValue": True,
            "help": "Spatial AQ adjusts the QP within a single frame based on content complexity. It allocates more bits to detailed or textured areas and fewer bits to flat, uniform areas.",
        },
        "FFTemporalAQToggle": {
            "level": 2,
            "label": "Temporal AQ",
            "default": False,
            "parentToggle": "FFMpegOptionsToggle",
            "requiredToggleValue": True,
            "help": "Temporal AQ adjusts the QP across multiple frames over time. It helps maintain a consistent visual quality by mitigating fluctuations in bitrate and quality between frames.",
        },
    },
    "Swap settings": {
        "FaceAntiFlickerEnableToggle": {
            "level": 1,
            "label": "Face anti-flicker (video)",
            "default": False,
            "help": "Removes shimmer and edge flicker of swapped faces between frames. The previous "
            "result is aligned to the current frame with optical flow and blended in only where they "
            "agree, so mouth and eye movements are not smeared. Applies to playback and recording. "
            "Runs on its own CPU thread ahead of display: about 10 ms of CPU per frame with 3 faces "
            "at 1080p and about 35 ms at 4K, where it barely keeps up with 30 fps. "
            "Resets on seeks and scene cuts.",
        },
        "FaceAntiFlickerStrengthSlider": {
            "level": 2,
            "label": "Anti-flicker strength",
            "min_value": "1",
            "max_value": "100",
            "default": "50",
            "step": 1,
            "parentToggle": "FaceAntiFlickerEnableToggle",
            "requiredToggleValue": True,
            "help": "How much of the aligned previous frame is blended into still-matching areas.",
        },
        "ForceSwapToggle": {
            "level": 1,
            "label": "Swap Original Faces",
            "default": True,
            "help": "Allow Swap Pipeline to run on Original Faces (Blank Target faces).",
        },
        "AutoSwapToggle": {
            "level": 1,
            "label": "Auto Swap",
            "default": False,
            "help": "Automatically Swap all faces using selected Source Faces/Embeddings when loading an video/image file",
        },
        "KeepInputToggle": {
            "level": 1,
            "label": "Keep Selected Input Faces / Embeddings",
            "default": False,
            "help": "Keep the selected Input Faces Or Embeddings when switching Target Media.",
        },
        "SwapOnlyBestMatchEnableToggle": {
            "level": 1,
            "label": "Swap Input Face only once",
            "default": False,
            "help": "When OFF (default), every detected face that meets its target card's Similarity Threshold can be swapped (several faces in one frame). When ON, at most one detection per target card is swapped — the highest similarity among those that pass the threshold. Similarity Threshold still applies in both modes.",
        },
        "VR180ModeEnableToggle": {
            "level": 1,
            "label": "Enable VR Mode",
            "default": False,
            "help": "Enable VR mode. This will treat the input video as spherical VR footage and apply face swapping within undistorted perspective crops. Set the projection and coverage below to match your video — the defaults are standard VR180.",
        },
        "VR180EyeModeSelection": {
            "level": 1,
            "label": "VR Eye Mode",
            "options": ["Both Eyes", "Single Eye"],
            "default": "Both Eyes",
            "help": "Select 'Both Eyes' for standard stereo VR video (left+right eye side-by-side). Select 'Single Eye' if the input video already contains only one eye's view (full frame = one view).",
            "parentToggle": "VR180ModeEnableToggle",
            "requiredToggleValue": True,
        },
        "VRProjectionSelection": {
            "level": 1,
            "label": "VR Projection",
            "options": ["Equirectangular", "Fisheye (equidistant)"],
            "default": "Equirectangular",
            "help": "How each eye's view is stored in the video frame. 'Equirectangular' is a latitude/longitude grid — the usual output of stitching tools such as Mistika VR or Canon EOS VR Utility, and correct for standard VR180. 'Fisheye (equidistant)' is a circular lens image where distance from the centre is proportional to the angle from the lens axis — used by 200° lens formats (MKX200, VRCA220, Fisheye190) and typical of unstitched single-lens-per-eye footage. Picking the wrong one makes swapped faces land in visibly the wrong place, so if crops look misaligned, try the other.",
            "parentToggle": "VR180ModeEnableToggle",
            "requiredToggleValue": True,
        },
        "VRCoverageSlider": {
            "level": 1,
            "label": "VR Coverage (per eye)",
            "min_value": "90",
            "max_value": "360",
            "default": "180",
            "step": 5,
            "help": "How many degrees of the sphere ONE eye's view covers horizontally. 180 = standard VR180 (the default, and identical to previous versions). 200 = 200° lens content such as MKX200. Use lower values for narrower footage, and 360 together with 'Single Eye' for a full monoscopic panorama. Vertical coverage is derived from this and the frame's aspect ratio, assuming square angular pixels, and is capped at 180° for equirectangular content. This is the coverage of the VIDEO, not the field of view you view it at — if your player recommends '110-150 FOV', that is a viewing zoom and does not necessarily mean the file covers 110-150°.",
            "parentToggle": "VR180ModeEnableToggle",
            "requiredToggleValue": True,
        },
        "VR180TileDetectionToggle": {
            "level": 1,
            "label": "VR Tiled Face Detection",
            "default": False,
            "help": "Run face detection on a grid of undistorted perspective crops covering the whole sphere your footage spans (24 crops at the default coverage) to catch faces missed by standard detection (faces near the poles, near an eye's edge, head tilted back, or very close to the camera). OFF by default — adds extra detector runs per keyframe. Enable only when standard detection misses faces.",
            "parentToggle": "VR180ModeEnableToggle",
            "requiredToggleValue": True,
        },
        "VR180MaxFOVSlider": {
            "level": 1,
            "label": "VR Max Crop FOV",
            "min_value": "60",
            "max_value": "150",
            "default": "120",
            "step": 5,
            "help": "Maximum field-of-view for per-face perspective crops. Increase for close-up or near-camera faces (previously hard-capped at 100°). Default: 120°.",
            "parentToggle": "VR180ModeEnableToggle",
            "requiredToggleValue": True,
        },
        "VR180CropResolutionSelection": {
            "level": 1,
            "label": "VR Crop Resolution",
            "options": ["512", "768", "1024"],
            "default": "512",
            "help": "Resolution of perspective crops used for face swapping. Higher values improve quality on high-resolution VR content at the cost of VRAM and processing time.",
            "parentToggle": "VR180ModeEnableToggle",
            "requiredToggleValue": True,
        },
        "EmbMergeMethodSelection": {
            "level": 1,
            "label": "Embedding Merge Method",
            "options": ["Mean", "Median"],
            "default": "Mean",
            "help": 'Select the method to merge facial embeddings. "Mean" averages the embeddings, while "Median" selects the middle value, providing more robustness to outliers.',
        },
    },
    "Detectors": {
        "RecognitionModelSelection": {
            "level": 1,
            "label": "Recognition Model",
            "options": [
                "Inswapper128ArcFace",
                "SimSwapArcFace",
                "GhostArcFace",
                "CSCSArcFace",
            ],
            "default": "Inswapper128ArcFace",
            "help": "Choose the ArcFace model to be used for comparing the similarity of faces. During swapping, the app picks the recognition backbone that matches the active swapper (e.g. HyperSwap-v1/v2/v3 use HyperSwapArcFace = w600k with fixed FaceFusion arcface_112_v2 align; ReHiFace-S uses Inswapper128ArcFace — the Recognition dropdown does not override that for swap inference). ArcFace alignment is pose-aware (automatic) for robust matching except HyperSwapArcFace.",
        },
        "DetectorModelSelection": {
            "level": 1,
            "label": "Face Detect Model",
            "options": [
                "RetinaFace",
                "Yolov8",
                "SCRFD",
                "Yunet",
                "Yunet-2023",
                "Yolov11 VR180",
                "Yolov12 VR180",
            ],
            "default": "RetinaFace",
            "help": "Select the face detection model. 'Yolov11 VR180' and 'Yolov12 VR180' are trained for VR180 content. To benchmark alternatives, use the same video and VISIOMASTER_PERF_BUNDLE=1; keep RecognitionModel matched to the swapper (e.g. Inswapper128ArcFace with Inswapper128).",
            "exec_function": control_actions.on_detector_model_selection_change,
            "exec_function_args": [],
        },
        "DetectorScoreSlider": {
            "level": 1,
            "label": "Detect Score",
            "min_value": "1",
            "max_value": "100",
            "default": "50",
            "step": 1,
            "help": "Set the confidence score threshold for face detection. Higher values ensure more confident detections but may miss some faces.",
        },
        "FaceDetectionIntervalSlider": {
            "level": 1,
            "label": "Detection Interval (Frames)",
            "min_value": "1",
            "max_value": "30",
            "default": "1",
            "step": 1,
            "help": "How often to run the full face detector. Higher values improve FPS but may lose fast-moving faces. 1 = Detect every frame (Slowest).",
        },
        "MaxFacesToDetectSlider": {
            "level": 1,
            "label": "Max No of Faces to Detect",
            "min_value": "1",
            "max_value": "50",
            "default": "20",
            "step": 1,
            "help": "Set the maximum number of faces to detect in a frame. When the frame holds more faces than this, the biggest ones are kept and the smaller ones are dropped, wherever they are in the frame.",
        },
        "AutoRotationToggle": {
            "level": 1,
            "label": "Auto Rotation",
            "default": False,
            "help": "Automatically rotate the input to detect faces in various orientations.",
        },
        "ManualRotationEnableToggle": {
            "level": 1,
            "label": "Manual Rotation",
            "default": False,
            "help": "Rotate the face detector to better detect faces at different angles.",
        },
        "ManualRotationAngleSlider": {
            "level": 2,
            "label": "Rotation Angle",
            "min_value": "0",
            "max_value": "270",
            "default": "0",
            "step": 90,
            "parentToggle": "ManualRotationEnableToggle",
            "requiredToggleValue": True,
            "help": "Set this to the angle of the input face angle to help with laying down/upside down/etc. Angles are read clockwise.",
        },
        "LandmarkDetectToggle": {
            "level": 1,
            "label": "Enable Landmark Detection",
            "default": False,
            "help": "Enable or disable facial landmark detection, which is used to refine face alignment.",
            "exec_function": control_actions.handle_landmark_state_change,
            "exec_function_args": ["LandmarkDetectToggle"],
        },
        "LandmarkDetectModelSelection": {
            "level": 2,
            "label": "Landmark Detect Model",
            "options": [
                "5",
                "68",
                "3d68",
                "98",
                "106",
                "203",
                "478",
                "tufa98",
                "tufa314",
                "orformer98",
                "hrffa",
            ],
            "default": "203",
            "parentToggle": "LandmarkDetectToggle",
            "requiredToggleValue": True,
            "help": (
                "Select the landmark detection model, where different models detect varying "
                "numbers of facial landmarks.\n\n"
                "tufa98 - TUFA (IJCV 2025), 98 points. Best accuracy on strongly angled "
                "faces of the models here. ~3.9 ms/face.\n"
                "tufa314 - the same TUFA network asked for its dense 314-point set. Costs "
                "the same as tufa98 (the ViT encoder dominates), and the swap itself uses "
                "the same 5 points, so pick it for a denser overlay rather than for a "
                "better swap.\n"
                "orformer98 - ORFormer (WACV 2025), 98 points. Built for occluded faces "
                "and also estimates which regions are hidden. ~5.9 ms/face.\n"
                "hrffa - HRFFA, 68 points. The only model here that works on a whole-head "
                "crop instead of a face crop, which is why it holds up past +-60 deg yaw "
                "and through heavy pitch or a fully rolled head where the others "
                "collapse. It runs a DEIMv2-Wholebody49 head detection pass first, so it "
                "costs one extra inference per frame; if that model is missing it falls "
                "back to a head box estimated from the face box and gets less "
                "accurate.\n\n"
                "All four use their own upright square crop and ignore "
                "'Detect From Points'. hrffa additionally ignores the 'Landmark Detect "
                "Score' slider - it reports no per-point confidence."
            ),
            "exec_function": control_actions.handle_landmark_model_selection_change,
            "exec_function_args": ["LandmarkDetectModelSelection"],
        },
        "YawNetEnableToggle": {
            "level": 2,
            "label": "Head Yaw (YawNet)",
            "default": False,
            "parentToggle": "LandmarkDetectToggle",
            "requiredToggleValue": True,
            "help": (
                "Estimate head yaw with YawNet, a full-circle (360 deg) pose model.\n\n"
                "The built-in yaw estimate is a ratio between the nose and the eyes, so "
                "it saturates near +-90 deg and reads a head turned fully away as "
                "roughly frontal. YawNet tells those apart, which lets the occluder / "
                "XSeg profile safeguard fire on the frames that actually need it.\n\n"
                "It needs a whole-head crop, so it runs one DEIMv2-Wholebody49 pass on "
                "the frame being processed (the same detector hrffa uses). YawNet itself "
                "is about 0.3 ms per face.\n\n"
                "This sits under 'Enable Landmark Detection': turning that off also "
                "turns this off, and the safeguard falls back to the landmark-based "
                "estimate."
            ),
        },
        "YawNetMinKappaDecimalSlider": {
            "level": 3,
            "label": "Min Confidence (kappa)",
            "min_value": "0.0",
            "max_value": "10.0",
            "default": "0.0",
            "step": 0.1,
            "decimals": 1,
            "parentToggle": "YawNetEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Discard head-angle readings whose confidence falls below this.\n\n"
                "0 (the default) accepts every reading. Note that 2.0 is YawNet's own "
                "neutral starting value rather than a confidence floor, so a threshold "
                "near it will reject ordinary predictions - start low.\n\n"
                "There is no established value for this: upstream's demo ignores "
                "confidence entirely. Run with debug logging to see the readings your "
                "footage actually produces before raising it."
            ),
        },
        "ShowYawNetRingToggle": {
            "developer": True,
            "level": 3,
            "label": "Show Head Yaw Ring",
            "default": False,
            "parentToggle": "YawNetEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Draw a YawNet orientation ring above each face in the preview.\n\n"
                "The needle points the way the head faces: down = toward the camera, "
                "right / left = turned to that side, up = facing away from the "
                "camera. Preview only - it never affects the rendered output."
            ),
        },
        "LandmarkDetectScoreSlider": {
            "level": 2,
            "label": "Landmark Detect Score",
            "min_value": "1",
            "max_value": "100",
            "default": "50",
            "step": 1,
            "parentToggle": "LandmarkDetectToggle",
            "requiredToggleValue": True,
            "help": "Set the confidence score threshold for facial landmark detection.",
        },
        "DetectFromPointsToggle": {
            "level": 2,
            "label": "Detect From Points",
            "default": False,
            "parentToggle": "LandmarkDetectToggle",
            "requiredToggleValue": True,
            "help": "Enable detection of faces from specified landmark points.",
        },
        "LandmarkMeanEyesToggle": {
            "level": 2,
            "label": "Use Mean Eyes",
            "default": False,
            "parentToggle": "LandmarkDetectToggle",
            "requiredToggleValue": True,
            "help": "Increases stability by averaging multiple points for eyes (Recommended for 203/478 models).",
        },
        "ShowLandmarksEnableToggle": {
            "developer": True,
            "level": 1,
            "label": "Show Landmarks",
            "default": False,
            "help": "Show Landmarks in realtime.",
        },
        "ShowAllDetectedFacesBBoxToggle": {
            "developer": True,
            "level": 1,
            "label": "Show Bounding Boxes",
            "default": False,
            "help": "Draw bounding boxes to all detected faces in the frame",
        },
        "KPSSmoothingEnableToggle": {
            "level": 1,
            "label": "Enable KPS Smoothing",
            "default": False,
            "help": "Enable temporal smoothing for facial keypoints (KPS) to reduce jittering and stabilize the face.",
        },
        "KPSEmaAlphaSlider": {
            "level": 2,
            "label": "EMA Alpha",
            "min_value": "1",
            "max_value": "100",
            "default": "35",
            "step": 1,
            "parentToggle": "KPSSmoothingEnableToggle",
            "requiredToggleValue": True,
            "help": "Controls the smoothing rigidity. Lower = more stable but lags, Higher = more responsive but may jitter. Default: 35.",
        },
    },
    "Face Tracking": {
        "FaceTrackingEnableToggle": {
            "level": 1,
            "label": "Enable Face Tracking (ByteTrack)",
            "default": False,
            "help": "Uses ByteTrack to maintain face identities across frames. Improves stability during occlusions and allows lower detection thresholds.",
            "exec_function": control_actions.handle_face_detector_tracking_reset,
            "exec_function_args": [],
        },
        "ByteTrackTrackThreshSlider": {
            "level": 2,
            "label": "Track Threshold",
            "min_value": "10",
            "max_value": "90",
            "default": "40",
            "step": 5,
            "parentToggle": "FaceTrackingEnableToggle",
            "requiredToggleValue": True,
            "help": "Minimum detection confidence to enter the high-confidence tracking pool (value ÷ 100). Lower values track more faces but may include false positives. Changing this resets the tracker.",
            "exec_function": control_actions.handle_face_detector_tracking_reset,
            "exec_function_args": [],
        },
        "ByteTrackMatchThreshSlider": {
            "level": 2,
            "label": "Match Threshold",
            "min_value": "10",
            "max_value": "99",
            "default": "80",
            "step": 5,
            "parentToggle": "FaceTrackingEnableToggle",
            "requiredToggleValue": True,
            "help": "IoU overlap threshold for matching detections to existing tracks (value ÷ 100). Lower values allow looser matching across frames. Changing this resets the tracker.",
            "exec_function": control_actions.handle_face_detector_tracking_reset,
            "exec_function_args": [],
        },
        "ByteTrackTrackBufferSlider": {
            "level": 2,
            "label": "Track Buffer (Frames)",
            "min_value": "1",
            "max_value": "120",
            "default": "30",
            "step": 1,
            "parentToggle": "FaceTrackingEnableToggle",
            "requiredToggleValue": True,
            "help": "Number of frames a lost track is remembered before being removed. Higher values handle longer occlusions but use more memory. Changing this resets the tracker.",
            "exec_function": control_actions.handle_face_detector_tracking_reset,
            "exec_function_args": [],
        },
        "ShowByteTrackBBoxToggle": {
            "developer": True,
            "level": 1,
            "label": "Show ByteTrack Bounding Boxes",
            "default": False,
            "help": "Draw ByteTrack tracked bounding boxes in orange. Use instead of 'Show Bounding Boxes' when face tracking is enabled.",
            "parentToggle": "FaceTrackingEnableToggle",
            "requiredToggleValue": True,
        },
    },
    "Frame Enhancer": {
        "FrameEnhancerEnableToggle": {
            "level": 1,
            "label": "Enable Frame Enhancer",
            "default": False,
            "help": "Enable frame enhancement for video inputs to improve visual quality.",
            "exec_function": control_actions.handle_frame_enhancer_state_change,
            "exec_function_args": ["FrameEnhancerEnableToggle"],
        },
        "FrameEnhancerTypeSelection": {
            "level": 2,
            "label": "Frame Enhancer Type",
            "options": [
                "CAS-Light",
                "RealEsrgan-x2-Plus",
                "RealEsrgan-x4-Plus",
                "RealEsr-General-x4v3",
                "BSRGan-x2",
                "BSRGan-x4",
                "UltraSharp-x4",
                "UltraMix-x4",
                "SPAN-4x",
                "SPAN-F-4x",
                "DDColor-Artistic",
                "DDColor",
                "DeOldify-Artistic",
                "DeOldify-Stable",
                "DeOldify-Video",
            ],
            "default": "RealEsrgan-x2-Plus",
            "parentToggle": "FrameEnhancerEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Select the frame enhancement model. CAS-Light is a fast GPU sharpen (CAS-style, no ONNX); "
                "use Blend to mix with the original. SPAN-4x / SPAN-F-4x are light SR models. "
                "For stronger detail use RealEsrgan-x4-Plus, UltraSharp-x4, or BSRGan-x4 (higher GPU cost)."
            ),
            "exec_function": control_actions.handle_enhancer_model_selection_change,
            "exec_function_args": ["FrameEnhancerTypeSelection"],
        },
        "FrameEnhancerBlendSlider": {
            "level": 2,
            "label": "Blend",
            "min_value": "0",
            "max_value": "100",
            "default": "100",
            "step": 1,
            "parentToggle": "FrameEnhancerEnableToggle",
            "requiredToggleValue": True,
            "help": "Blends the enhanced results back into the original frame.",
        },
        "FrameEnhancerTemporalSmoothSlider": {
            "level": 2,
            "label": "Video temporal smooth",
            "min_value": "0",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "FrameEnhancerEnableToggle",
            "requiredToggleValue": True,
            "help": "Reduces frame-to-frame flicker from per-frame upscalers by blending with the previous displayed frame (ordered playback). Resets on seeks, buffer flushes, non-sequential frames, or large scene changes. 0 = off.",
        },
    },
    "Pipeline Upscaler": {
        "PipelineUpscalerEnableToggle": {
            "level": 1,
            "label": "Enable pipeline upscaler (last stage)",
            "default": False,
            "help": (
                "Run a last-stage enhancer after the full face pipeline (swap, restore, "
                "frame enhancer, MuseTalk). HYPIR is one-step restoration (best for play). "
                "PMRF is slower tiled 2× export. FlashVSR Tiny streams one LQ canvas "
                "(not 4K tiles). SeedVR2 is heavier. First enable downloads several GB "
                "from Hugging Face. Use Number of Threads = 1. On 16 GB GPUs the first "
                "frame can take a while. If CUDA runs out of memory, playback continues "
                "with a bicubic resize. Disable the ONNX Frame Enhancer unless you want "
                "stacked upscaling."
            ),
            "exec_function": control_actions.handle_pipeline_upscaler_toggle_change,
            "exec_function_args": ["PipelineUpscalerEnableToggle"],
        },
        "PipelineUpscalerTypeSelection": {
            "level": 2,
            "label": "Upscaler model",
            "options": [
                "HYPIR SD2",
                "PMRF 2x",
                "FlashVSR Tiny",
                "FlashVSR Full",
                "FlashVSR+ Turbo (recordings)",
                "SeedVR2 3B",
                "SeedVR2 7B",
            ],
            "default": "HYPIR SD2",
            "parentToggle": "PipelineUpscalerEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "HYPIR SD2: one-step SD2.1+LoRA restoration (play/preview; 1× keeps "
                "resolution). PMRF 2x: tiled face/restoration then resize (export). "
                "FlashVSR Tiny: works at the output size up to about 768×1024 (less if "
                "VRAM is short), then resizes; 2 to 4 s per frame on an RTX 5070 Ti. "
                "FlashVSR Full: same DiT plus Wan VAE. FlashVSR+ Turbo: only for "
                "recordings, not for preview, images or webcam display. It upscales "
                "the saved video in the background and replaces it when done; about "
                "0.1 s per frame for a 768×640 result and 0.6 s for 1080p on an RTX "
                "5070 Ti. 1080p needs about 11 GB of free VRAM; with less, it works "
                "at a lower resolution and resizes the result. Skipped for HDR "
                "recordings. First use downloads about 7 GB. SeedVR2 3B/7B: one-step "
                "restoration (3B fp8 is lighter; 7B fp16 needs much more VRAM)."
            ),
            "exec_function": control_actions.handle_pipeline_upscaler_type_change,
            "exec_function_args": ["PipelineUpscalerTypeSelection"],
        },
        "PipelineUpscalerScaleSelection": {
            "level": 2,
            "label": "Output scale",
            "options": ["1x", "2x", "4x"],
            "default": "1x",
            "parentToggle": "PipelineUpscalerEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Spatial multiplier of the finished frame. 1× restores in place (HYPIR). "
                "2× is the PMRF export path. FlashVSR is trained for 4×. FlashVSR+ Turbo "
                "works at the output size: use 2× or 4×, because at 1× it redraws eyes, "
                "mouth and fine detail instead of adding any. SeedVR2 uses this "
                "as target shortest-edge = input shortest-edge × scale."
            ),
        },
        "PipelineUpscalerColorFixToggle": {
            "level": 2,
            "label": "Color fix",
            "default": True,
            "parentToggle": "PipelineUpscalerEnableToggle",
            "requiredToggleValue": True,
            "help": "Match output color to the pre-upscale frame (wavelet / LAB). Recommended on.",
        },
        "PipelineUpscalerTiledVaeToggle": {
            "level": 2,
            "label": "Tiled VAE (lower VRAM, SeedVR2)",
            "default": True,
            "parentToggle": "PipelineUpscalerEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "SeedVR2: tile VAE encode/decode. PMRF always tiles at 512. FlashVSR "
                "runs a single streaming canvas (not a 4K tile grid)."
            ),
        },
    },
    "Webcam and Virtualcam Settings": {
        "ScreenCaptureMonitorSelection": {
            "level": 2,
            "label": "Captura de pantalla — monitor (índice mss)",
            "options": ["0", "1", "2", "3", "4", "5", "6"],
            "default": "1",
            "help": "Índice mss: 1 = pantalla principal; 2+ = monitores extra; 0 = escritorio virtual completo (todos los monitores).",
        },
        "ScreenCaptureMaxFPSSelection": {
            "level": 2,
            "label": "Captura de pantalla — FPS objetivo",
            "options": ["15", "23", "30", "60"],
            "default": "30",
            "help": "Velocidad objetivo de vista previa; resoluciones altas pueden ir más lentas.",
        },
        "ScreenCaptureRegionModeSelection": {
            "level": 2,
            "label": "Captura de pantalla — modo de región",
            "options": ["Full monitor", "Custom region"],
            "default": "Full monitor",
            "help": "Monitor completo o región rectangular. En modo personalizado use el campo de texto o el botón para dibujar en pantalla.",
        },
        "ScreenCaptureRegionRectText": {
            "level": 2,
            "label": "Región (izq, arriba, ancho, alto)",
            "default": "",
            "width": 220,
            "help": "Píxeles en coordenadas de escritorio global (como mss). Ejemplo: 100,100,1280,720. Pulse «Dibujar región» para elegir con el ratón.",
            "parentSelection": "ScreenCaptureRegionModeSelection",
            "requiredSelectionValue": "Custom region",
        },
        "ScreenCapturePickRegionScreenAction": {
            "level": 2,
            "label": "Selección de región",
            "button_label": "Dibujar región en pantalla…",
            "help": "Pantalla completa atenuada: arrastre un rectángulo sobre el área a capturar. Escape cancela.",
            "click_handler": control_actions.start_screen_capture_region_picker,
            "parentSelection": "ScreenCaptureRegionModeSelection",
            "requiredSelectionValue": "Custom region",
        },
        "WebcamMaxNoSelection": {
            "level": 2,
            "label": "Webcam Max No",
            "options": ["1", "2", "3", "4", "5", "6"],
            "default": "1",
            "help": "Select the maximum number of webcam streams to allow for face swapping.",
        },
        "WebcamBackendSelection": {
            "level": 2,
            "label": "Webcam Backend",
            "options": ["Default", "DirectShow", "MSMF", "V4L", "V4L2", "GSTREAMER"],
            "default": "Default",
            "help": "Choose the backend for accessing webcam input.",
        },
        "WebcamMaxResSelection": {
            "level": 2,
            "label": "Webcam Resolution",
            "options": [
                "480x360",
                "640x480",
                "1280x720",
                "1366x768",
                "1920x1080",
                "2560x1440",
                "3840x2160",
            ],
            "default": "1280x720",
            "help": "Select the maximum resolution for webcam input.",
        },
        "WebCamMaxFPSSelection": {
            "level": 2,
            "label": "Webcam FPS",
            "options": ["23", "30", "60"],
            "default": "30",
            "help": "Set the maximum frames per second (FPS) for webcam input. For live preview/virt cam, "
            "stale frames waiting before face detection are dropped so the GPU works on the freshest capture "
            "(set VISIOMASTER_LIVE_DROP_LOG=1 to log drops).",
        },
        "SendVirtCamFramesEnableToggle": {
            "level": 1,
            "label": "Send Frames to Virtual Camera",
            "default": False,
            "help": "Send the swapped video/webcam output to virtual camera for using in external applications",
            "exec_function": control_actions.toggle_virtualcam,
            "exec_function_args": [],
        },
        "VirtCamBackendSelection": {
            "level": 1,
            "label": "Virtual Camera Backend",
            "options": ["obs", "unitycapture"],
            "default": "obs",
            "help": "Choose the backend based on the Virtual Camera you have set up",
            "parentToggle": "SendVirtCamFramesEnableToggle",
            "requiredToggleValue": True,
            "exec_function": control_actions.enable_virtualcam,
            "exec_funtion_args": [],
        },
    },
    "MuseTalk": {
        "MuseTalkCompileToggle": {
            "level": 1,
            "label": "MuseTalk: torch.compile (faster, slower load)",
            "default": False,
            "help": "Compile MuseTalk's UNet + VAE with torch.compile for ~1.3× "
            "faster lip-sync preview. First enable takes several minutes of "
            "warmup; later loads ~1 minute once the Inductor cache is warm. "
            "Only applies when MuseTalk Lip-Sync is enabled; toggling reloads "
            "the model. Override with VISOFUSION_MUSETALK_COMPILE=0/1.",
            "exec_function": control_actions.handle_musetalk_compile_change,
            "exec_function_args": ["MuseTalkCompileToggle"],
        },
    },
    "Misc": {
        "DeveloperModeEnableToggle": {
            "level": 1,
            "label": "Developer Mode",
            "default": False,
            "help": "Show diagnostic and developer settings: TensorRT batch profiles, pipeline profiling, benchmark mode, debug overlays and console info.",
            "exec_function": control_actions.apply_developer_mode,
        },
        "TargetMediaFolderRecursiveToggle": {
            "level": 1,
            "label": "Target Media Include Subfolders",
            "default": False,
            "help": "Include all files from Subfolders when choosing Target Media Folder",
        },
        "InputFacesFolderRecursiveToggle": {
            "level": 1,
            "label": "Input Faces Include Subfolders",
            "default": False,
            "help": "Include all files from Subfolders when choosing Input Faces Folder",
        },
        "ImageFormatToggle": {
            "level": 1,
            "label": "Save Output Image in JPG Format",
            "default": False,
            "help": "Saves the output image from Save Image or Batch Process to JPG format instead of PNG.",
        },
        "CommandLineDebugEnableToggle": {
            "developer": True,
            "level": 1,
            "label": "Commandline Infos",
            "default": False,
            "help": "used restore strenght and needed itterations in Commandline + jpeg/mpeg infos",
        },
        "AutoSaveWorkspaceToggle": {
            "level": 1,
            "label": "Auto Save Workspace",
            "default": False,
            "help": "Auto Saves Workspace .json in output folder at end of recording (only the status at end of recording)",
        },
        "AutoSaveLastWorkspaceToggle": {
            "level": 1,
            "label": "Auto Save Last Workspace",
            "default": False,
            "help": "Auto Saves last_workspace.json in the project root at end of recording (only the status at end of recording)",
        },
        "AutoLoadWorkspaceToggle": {
            "level": 1,
            "label": "Auto Load Last Workspace",
            "default": False,
            "help": 'Do not show the "load last workspace" dialog when open then app, always load last workspace.',
        },
    },
    "Experimental Settings (very experimental, better don´t touch)": {
        "ActivateexperimentalsettingsEnableToggle": {
            "hidden": True,
            "level": 1,
            "label": "Experimental settings",
            "default": False,
            "help": "Enable AutoColor Transfer: 1. Hans Test without mask, 2. Hans Test with mask, 3. DFL Method without mask, 4. DFL Original Method.",
        },
        "AnalyseImageEnableToggle": {
            "hidden": True,
            "level": 2,
            "label": "Analyse Image",
            "default": False,
            "parentToggle": "ActivateexperimentalsettingsEnableToggle",
            "requiredToggleValue": True,
            "help": "Image analysis",
        },
        #        'DFLXSegBGEnableToggle': {
        #            'level': 2,
        #            'label': 'Xseg 2 Background',
        #            'default': False,
        #            'parentToggle': 'ActivateexperimentalsettingsEnableToggle',
        #            'requiredToggleValue': True,
        #            'help': 'Enable second XSeg Mask for Inside the Face. not working well atm. (uses Faceparser on swap)'
        #        },
        #        'OccluderMaskBgSlider': {
        #            'level': 3,
        #            'label': 'Xseg 2 Background Adjust',
        #            'min_value': '-40',
        #            'max_value': '40',
        #            'default': '-10',
        #            'step': 1,
        #            'parentToggle': 'DFLXSegBGEnableToggle',
        #            'requiredToggleValue': True,
        #            'help': 'Adjust where the second Xseg Mask gets applied.'
        #        },
        "get_cropped_face_kpsTypeSelection": {
            "hidden": True,
            "level": 2,
            "label": "get cropped face kps",
            "options": ["NEAREST", "BILINEAR"],
            "default": "BILINEAR",
            "parentToggle": "ActivateexperimentalsettingsEnableToggle",
            "requiredToggleValue": True,
            "help": "Experimental! for basic functionality testing. changes the interpolation type for necessary pipeline functions (resize/rotation/etc. of image). caution, influences Autorestore calculation",
        },
        "original_face_128_384TypeSelection": {
            "hidden": True,
            "level": 2,
            "label": "original_128_384",
            "options": ["NEAREST", "BILINEAR"],
            "default": "BILINEAR",
            "parentToggle": "ActivateexperimentalsettingsEnableToggle",
            "requiredToggleValue": True,
            "help": "Experimental! for basic functionality testing. changes the interpolation type for necessary pipeline functions (resize/rotation/etc. of image). caution, influences Autorestore calculation",
        },
        "original_face_512TypeSelection": {
            "hidden": True,
            "level": 2,
            "label": "original_512",
            "options": ["NEAREST", "BILINEAR"],
            "default": "BILINEAR",
            "parentToggle": "ActivateexperimentalsettingsEnableToggle",
            "requiredToggleValue": True,
            "help": "Experimental! for basic functionality testing. changes the interpolation type for necessary pipeline functions (resize/rotation/etc. of image). caution, influences Autorestore calculation",
        },
        "UntransformTypeSelection": {
            "hidden": True,
            "level": 2,
            "label": "Untransform",
            "options": ["NEAREST", "BILINEAR"],
            "default": "BILINEAR",
            "parentToggle": "ActivateexperimentalsettingsEnableToggle",
            "requiredToggleValue": True,
            "help": "Experimental! for basic functionality testing. changes the interpolation type for necessary pipeline functions (resize/rotation/etc. of image). caution, influences Autorestore calculation",
        },
        "ScalebackFrameTypeSelection": {
            "hidden": True,
            "level": 2,
            "label": "Scaleback Frame",
            "options": ["NEAREST", "BILINEAR", "BICUBIC"],
            "default": "BILINEAR",
            "parentToggle": "ActivateexperimentalsettingsEnableToggle",
            "requiredToggleValue": True,
            "help": "Experimental! for basic functionality testing. changes the interpolation type for necessary pipeline functions (resize/rotation/etc. of image). caution, influences Autorestore calculation",
        },
        "expression_faceeditor_t256TypeSelection": {
            "hidden": True,
            "level": 2,
            "label": "Expression_faceeditor_t256",
            "options": ["NEAREST", "BILINEAR"],
            "default": "BILINEAR",
            "parentToggle": "ActivateexperimentalsettingsEnableToggle",
            "requiredToggleValue": True,
            "help": "Experimental! for basic functionality testing. changes the interpolation type for necessary pipeline functions (resize/rotation/etc. of image). caution, influences Autorestore calculation",
        },
        "expression_faceeditor_backTypeSelection": {
            "hidden": True,
            "level": 2,
            "label": "Expression_faceeditor_back",
            "options": ["NEAREST", "BILINEAR"],
            "default": "BILINEAR",
            "parentToggle": "ActivateexperimentalsettingsEnableToggle",
            "requiredToggleValue": True,
            "help": "Experimental! for basic functionality testing. changes the interpolation type for necessary pipeline functions (resize/rotation/etc. of image). caution, influences Autorestore calculation",
        },
        "block_shiftTypeSelection": {
            "hidden": True,
            "level": 2,
            "label": "block shift",
            "options": ["NEAREST", "BILINEAR"],
            "default": "NEAREST",
            "parentToggle": "ActivateexperimentalsettingsEnableToggle",
            "requiredToggleValue": True,
            "help": "Experimental! for basic functionality testing. changes the interpolation type for necessary pipeline functions (resize/rotation/etc. of image). caution, influences Autorestore calculation",
        },
        "AntialiasTypeSelection": {
            "hidden": True,
            "level": 2,
            "label": "Antialias",
            "options": ["False", "True"],
            "default": "False",
            "parentToggle": "ActivateexperimentalsettingsEnableToggle",
            "requiredToggleValue": True,
            "help": "Experimental! most of the time no visual effect, in rare cases minor effect",
        },
    },
}

CAMERA_BACKENDS = {
    "Default": cv2.CAP_ANY,
    "DirectShow": cv2.CAP_DSHOW,
    "MSMF": cv2.CAP_MSMF,
    "V4L": cv2.CAP_V4L,
    "V4L2": cv2.CAP_V4L2,
    "GSTREAMER": cv2.CAP_GSTREAMER,
}
