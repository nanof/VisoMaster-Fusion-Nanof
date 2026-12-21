from typing import TYPE_CHECKING, Any
from pathlib import Path
import os
import traceback

import cv2
import numpy as np
import torch
from torchvision.transforms import v2
from PIL import Image

from PySide6 import QtCore, QtWidgets
import qdarktheme

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow
import app.helpers.miscellaneous as misc_helpers
from app.helpers import detector_internal_size_ui
import app.ui.widgets.widget_components as widget_components
from app.ui.widgets.actions import common_actions as common_widget_actions

#'''
#    Define functions here that has to be executed when value of a control widget (In the settings tab) is changed.
#    The first two parameters should be the MainWindow object and the new value of the control
#'''


# GPEN ONNX names used by FaceRestorers.model_map. With provider **Custom**, inference
# uses GPENTorch + lazy init — eager ORT InferenceSession on the GUI thread (especially
# FP16) can block the UI for a long time or appear frozen; ORT is still loaded on demand
# from the worker if Custom inference fails.
_GFPGAN_ORT_MODELS: frozenset[str] = frozenset({"GFPGANv1.4", "GFPGAN1024"})
_GPEN_ORT_SKIP_WHEN_CUSTOM: frozenset[str] = frozenset(
    {
        "GPENBFR256",
        "GPENBFR256FP16",
        "GPENBFR512",
        "GPENBFR1024",
        "GPENBFR2048",
    }
)


def _skip_eager_ort_load_for_gpen_custom(
    main_window: "MainWindow", onnx_model_name: str
) -> bool:
    mp = main_window.models_processor
    if onnx_model_name in _GFPGAN_ORT_MODELS:
        return mp.device == "cuda" and torch.cuda.is_available()
    if mp.provider_name != "Custom":
        return False
    return onnx_model_name in _GPEN_ORT_SKIP_WHEN_CUSTOM


def _maybe_warm_gfpgan_torch_restorer(
    main_window: "MainWindow", restorer_display_name: str
) -> None:
    """Build GFPGANTorch in the background after UI selection (avoids ORT/TRT on select)."""
    if restorer_display_name not in ("GFPGAN-v1.4", "GFPGAN-1024"):
        return
    mp = main_window.models_processor
    if mp.device != "cuda" or not torch.cuda.is_available():
        return
    is_1024 = restorer_display_name == "GFPGAN-1024"
    import threading

    def _warm() -> None:
        try:
            mp.face_restorers._get_gfpgan_runner(is_1024=is_1024)
        except Exception as e:
            print(f"[GFPGANTorch] Warm-up failed (non-fatal): {e}", flush=True)

    threading.Thread(target=_warm, daemon=True, name="GFPGANWarmUp").start()


def on_detector_model_selection_change(main_window: "MainWindow", new_model: str):
    """Show/hide detector letterbox combo and fill supported sizes for the selected model."""
    detector_internal_size_ui.sync_detector_internal_size_combo(main_window, new_model)


def on_swap_model_selection_change(main_window: "MainWindow", new_model: str):
    """When SwapModelSelection changes, drop stale HyperSwapArcFace caches.

    HyperSwap identity uses a different align than Inswapper128ArcFace on the same
    w600k ONNX. Cached vectors from a previous session must not stick after the user
    changes the swapper.

    Also drop the paused-preview primary-restorer cache: it used to key only on
    restorer params, so a swapper change could paste an old restored crop with the
    new alignment tform (face looks shifted until play).
    """
    from app.helpers.hyperswap_embedding import (
        HYPERSWAP_SWAPPER_MODELS,
        invalidate_hyperswap_arcface_embeddings,
    )

    video_processor = getattr(main_window, "video_processor", None)
    if video_processor is not None:
        video_processor.clear_restorer_infer_cache()

    cleared = invalidate_hyperswap_arcface_embeddings(main_window)
    if cleared and new_model in HYPERSWAP_SWAPPER_MODELS:
        print(
            f"[INFO] Cleared {cleared} cached HyperSwapArcFace store(s); "
            "identity will recompute on next swap.",
            flush=True,
        )
    common_widget_actions.refresh_frame(main_window)


def handle_face_detector_tracking_reset(main_window: "MainWindow", value):
    """Resets the tracker instance when tracking is toggled or media changes."""
    main_window.models_processor.face_detectors.reset_tracker()
    # When ByteTrack is disabled, reset its child toggle so it doesn't stay True
    # while hidden (parentToggle mechanism only hides the widget, it doesn't reset the value).
    if not value:
        main_window.control["ShowByteTrackBBoxToggle"] = False
        widget = main_window.parameter_widgets.get("ShowByteTrackBBoxToggle")
        if widget is not None:
            widget.blockSignals(True)
            widget.setChecked(False)
            widget.blockSignals(False)
    common_widget_actions.refresh_frame(main_window)


def handle_swap_all_match_mode_toggle(
    main_window: "MainWindow", toggle_value: bool, mode: str
) -> None:
    """Keep Swap-all-by-index and Swap-all-by-random mutually exclusive.

    Leaving swap-all collapses the multi-checked input pool to the first face so
    normal matching does not suddenly blend every face that was only in the pool.
    """
    from app.helpers.swap_all_match import collapse_checked_inputs_to_first
    from app.ui.widgets.actions import list_view_actions

    this_key = (
        "SequentialTargetMatchEnableToggle"
        if mode == "index"
        else "RandomTargetMatchEnableToggle"
    )
    other_key = (
        "RandomTargetMatchEnableToggle"
        if mode == "index"
        else "SequentialTargetMatchEnableToggle"
    )

    if toggle_value:
        if main_window.control.get(other_key, False):
            main_window.control[other_key] = False
            other_widget = main_window.parameter_widgets.get(other_key)
            if other_widget is not None:
                other_widget.blockSignals(True)
                other_widget.setChecked(False)
                other_widget.blockSignals(False)
                common_widget_actions.show_hide_related_widgets(
                    main_window, other_widget, other_key, False
                )

            reset = getattr(
                main_window.video_processor, "reset_sequential_rotate_stabilizer", None
            )
            if callable(reset):
                reset()
    else:
        # update_control() runs this before writing the new value, so control still
        # holds the previous state. set_control_widgets_values() instead replays every
        # exec_function against already-applied values, and collapsing there would
        # silently drop a multi-face selection the user never made in swap-all.
        was_active = main_window.control.get(this_key, False)
        if was_active and not main_window.control.get(other_key, False):
            collapse_checked_inputs_to_first(main_window)

    # Target-face cards advertise a blended source count that does not apply while
    # swap-all hands one checked input to each detected face.
    list_view_actions.refresh_target_face_display_labels(main_window)


def change_execution_provider(main_window: "MainWindow", new_provider):
    if new_provider == main_window.models_processor.provider_name:
        common_widget_actions.update_gpu_memory_progressbar(main_window)
        return
    main_window.video_processor.stop_processing()
    main_window.models_processor.switch_providers_priority(new_provider)
    main_window.models_processor.clear_gpu_memory()
    reload_musetalk_if_enabled(main_window)
    reload_pipeline_upscaler_if_enabled(main_window)
    main_window.models_processor.face_detectors.clear_declared_input_side_cache()
    detector_internal_size_ui.sync_detector_internal_size_combo(main_window)
    common_widget_actions.update_gpu_memory_progressbar(main_window)


def change_gpu_index(main_window: "MainWindow", new_gpu_index):
    try:
        requested = int(new_gpu_index)
    except (TypeError, ValueError):
        requested = 0
    resolved = main_window.models_processor.clamp_gpu_index(requested)
    if resolved == main_window.models_processor.gpu_index:
        common_widget_actions.update_gpu_memory_progressbar(main_window)
        return
    main_window.video_processor.stop_processing()
    main_window.models_processor.set_gpu_index(resolved)
    try:
        import torch

        if torch.cuda.is_available() and int(resolved) < int(torch.cuda.device_count()):
            _gpu_nm = torch.cuda.get_device_name(int(resolved))
        else:
            _gpu_nm = "cuda"
    except Exception:
        _gpu_nm = "cuda"
    print(
        f"[INFO] Primary CUDA device → {int(resolved)}: {_gpu_nm} "
        f"(TensorRT cache under tensorrt-engines/gpu{int(resolved)})",
        flush=True,
    )
    main_window.models_processor.switch_providers_priority(
        main_window.models_processor.provider_name
    )
    main_window.models_processor.clear_gpu_memory()
    reload_musetalk_if_enabled(main_window)
    reload_pipeline_upscaler_if_enabled(main_window)
    main_window.models_processor.face_detectors.clear_declared_input_side_cache()
    detector_internal_size_ui.sync_detector_internal_size_combo(main_window)
    common_widget_actions.update_gpu_memory_progressbar(main_window)


def apply_saved_execution_provider(main_window: "MainWindow") -> None:
    """Sync ONNX/custom provider from control before any preview runs (e.g. workspace load).

    Without this, the first process_current_frame can load models with the default
    TensorRT stack while control already says Custom; a later change_execution_provider
    then clears GPU and fights parameter restore.
    """
    key = "ProvidersPrioritySelection"
    if key not in main_window.control:
        return
    desired = main_window.control[key]
    if desired == main_window.models_processor.provider_name:
        return
    main_window.video_processor.stop_processing()
    try:
        main_window.models_processor.switch_providers_priority(desired)
    except (RuntimeError, ValueError) as e:
        print(f"[WARN] Could not apply saved execution provider '{desired}': {e}")
    else:
        main_window.models_processor.face_detectors.clear_declared_input_side_cache()
        detector_internal_size_ui.sync_detector_internal_size_combo(main_window)
    common_widget_actions.update_gpu_memory_progressbar(main_window)
    # Custom provider uses lazy initialisation: each CUDA graph runner is built
    # on first use and a build-progress dialog is shown at that point.  Do NOT
    # pre-warm all models here — that would load every model into VRAM at once
    # regardless of which ones the user actually needs, wasting GPU memory.


def apply_saved_gpu_index(main_window: "MainWindow") -> None:
    from app.ui.widgets.actions import gpu_settings_actions

    gpu_settings_actions.apply_saved_gpu_settings(main_window)


def warm_up_active_models_for_custom(main_window: "MainWindow") -> None:
    """BUG-C04: Pre-build Custom-provider CUDA graph runners for the currently
    active pipeline in a background thread so the first processed frame does not
    stall while sequential lazy builds run (20–60 s total on first use).

    Called from process_swap_faces() when the button is enabled with the Custom
    provider active.  Builds only the runners that match the current UI settings.
    Each runner is guarded by its own init lock, so if the FrameWorker arrives
    first it simply waits for the background build to finish — there is no race.
    """
    import threading

    def _build():
        mp = main_window.models_processor
        control = main_window.control

        try:
            # Core: face detector
            detector = control.get("DetectorTypeSelection", "RetinaFace")
            if detector == "Yolov8":
                mp.face_detectors._get_yolo_runner()
            else:
                mp.face_detectors._get_det10g_runner()

            # Core: primary landmark model (always needed for keypoints)
            mp.face_landmark_detectors._get_landmark203_runner()

            # Core: ArcFace + InSwapper (only for Inswapper128)
            swapper = control.get("FaceSwapperTypeSelection", "Inswapper128")
            if swapper == "Inswapper128":
                mp.face_swappers._get_w600k_runner()
                mp.face_swappers._get_inswapper_runner_b1()

            # Conditional: face mask / occlusion
            mask_type = control.get("FaceMaskTypeSelection", "")
            if mask_type == "FaceParser":
                mp.face_masks._get_faceparser_runner()
            elif mask_type == "Occluder":
                mp.face_masks._get_occluder_runner()
            elif mask_type in ("XSeg", "XSeg Mouth"):
                mp.face_masks._get_xseg_runner()

            # Conditional: face editor (needs landmark478)
            if control.get("FaceEditorEnableToggle", False):
                mp.face_landmark_detectors._get_landmark478_runner()

            # Conditional: restorers
            restorer = control.get("FaceRestorerTypeSelection", "")
            if "GPEN" in restorer:
                if restorer in (
                    "GPEN-256 FP16 (HF)",
                    "GPEN-256 Fast FP16 (128→256)",
                ):
                    mp.face_restorers._get_gpen_runner(256, "fp16hf")
                else:
                    parts = restorer.split("-")
                    size = int(parts[-1]) if parts and parts[-1].isdigit() else 256
                    mp.face_restorers._get_gpen_runner(size, "std")
            elif restorer == "RestoreFormer++":
                mp.face_restorers._get_restoreformer_runner()
            elif restorer == "GFPGAN-v1.4":
                mp.face_restorers._get_gfpgan_runner(is_1024=False)
            elif restorer == "GFPGAN-1024":
                mp.face_restorers._get_gfpgan_runner(is_1024=True)
            elif restorer == "CodeFormer":
                mp.face_restorers._get_codeformer_torch()

            # Conditional: RefLDM denoiser
            if control.get("RefLDMEnableToggle", False):
                mp.face_restorers._get_ref_ldm_encoder_runner()
                mp.face_restorers._get_ref_ldm_decoder_runner()
                mp.face_restorers._get_ref_ldm_unet_torch()

        except Exception as e:
            print(f"[Custom] Smart warm-up error (non-fatal): {e}")

    threading.Thread(target=_build, daemon=True, name="CustomSmartWarmUp").start()


def change_threads_number(main_window: "MainWindow", new_threads_number):
    main_window.video_processor.set_number_of_threads(new_threads_number)
    torch.cuda.empty_cache()
    common_widget_actions.update_gpu_memory_progressbar(main_window)


def on_keep_controls_active_toggle(main_window: "MainWindow", enabled: bool) -> None:
    """Re-enable parameters when turning on *Keep Controls Active* mid-session.

    If the UI was locked because playback started without keep-controls, this
    restores editors (including GPU weight spinboxes) without restarting.
    """
    if not enabled:
        return
    from app.ui.widgets.actions import layout_actions

    layout_actions.enable_all_parameters_and_control_widget(main_window)


# theme name -> (qss file, qdarktheme base theme, primary color override)
_THEME_STYLES: dict[str, tuple[str, str, str | None]] = {
    "Glass Studio": ("glass_studio.qss", "dark", "#d0bcff"),
    "Dark": ("dark_styles.qss", "dark", None),
    "Light": ("light_styles.qss", "light", None),
    "Dark-Blue": ("dark_blue.qss", "dark", None),
    "True-Dark": ("true_dark.qss", "dark", None),
    "OLED-Black": ("oled_black.qss", "dark", None),
    "Windows11-Dark": ("windows11_dark.qss", "dark", "#4cc2ff"),
    "Solarized-Dark": ("solarized_dark.qss", "dark", None),
    "Solarized-Light": ("solarized_light.qss", "light", None),
    "Dracula": ("dracula.qss", "dark", None),
    "Nord": ("nord.qss", "dark", None),
    "Gruvbox": ("gruvbox.qss", "dark", None),
    "Monokai": ("monokai.qss", "dark", None),
}


def build_theme_stylesheet(theme_name: str) -> str:
    """Full application stylesheet for a ``ThemeSelection`` value ("" if unknown)."""
    entry = _THEME_STYLES.get(theme_name)
    if entry is None:
        return ""
    filename, base_theme, primary = entry
    styles_dir = Path(__file__).resolve().parent.parent.parent / "styles"
    with open(styles_dir / filename, "r", encoding="utf-8") as f:
        _style = f.read()
    return (
        qdarktheme.load_stylesheet(
            theme=base_theme, custom_colors={"primary": primary or "#4090a3"}
        )
        + "\n"
        + _style
    )


def apply_developer_mode(main_window: "MainWindow", enabled) -> None:
    """Settings → Misc: show or hide the rows flagged "developer" in the layout data."""
    enabled = bool(enabled)
    widgets = main_window.developer_widgets
    for widget in widgets.values():
        widget._layout_hidden = not enabled
    parents: set[str] = set()
    for name, widget in widgets.items():
        layout_info = widget.group_layout_data.get(name, {})
        parent_names = [
            layout_info.get("parentSelection", ""),
            *str(layout_info.get("parentToggle", "")).replace("|", "&").split("&"),
        ]
        parent_names = [p.strip() for p in parent_names if p.strip()]
        if parent_names:
            parents.update(parent_names)
        else:
            common_widget_actions.set_parameter_row_visibility(widget, enabled)
    for parent_name in parents:
        parent_widget = main_window.parameter_widgets.get(parent_name)
        if parent_widget is not None:
            common_widget_actions.show_hide_related_widgets(
                main_window, parent_widget, parent_name
            )
    for group_box, section_widgets in main_window.developer_sections:
        group_box.setVisible(any(not w._layout_hidden for w in section_widgets))


def change_theme(main_window: "MainWindow", new_theme):
    app = QtWidgets.QApplication.instance()

    _style = build_theme_stylesheet(new_theme)
    # Re-applying an identical stylesheet still repolishes every widget (seconds
    # with the full UI built), e.g. when main.py pre-applied the saved theme.
    if app.styleSheet() != _style:
        app.setStyleSheet(_style)
    main_window._vram_high_style_active = None
    common_widget_actions.update_gpu_memory_progressbar(main_window)
    main_window.update()


def handle_pynv_decode_toggle(main_window: "MainWindow", enabled: bool) -> None:
    """Switch the open video between NVDEC (PyNvVideoCodec) and OpenCV decoding."""
    prefer_gpu = bool(enabled)
    # update_control() runs exec_function before storing the value.
    main_window.control["PyNvVideoCodecDecodeToggle"] = prefer_gpu
    vp = getattr(main_window, "video_processor", None)
    if (
        vp is None
        or getattr(vp, "file_type", None) != "video"
        or not getattr(vp, "media_path", None)
    ):
        return

    if getattr(vp, "processing", False) or getattr(vp, "is_processing_segments", False):
        backend = "NVDEC (GPU)" if prefer_gpu else "OpenCV (CPU)"
        print(
            f"[INFO] Video decoding backend set to {backend}; "
            "it applies after playback/recording stops."
        )
        return

    cap = getattr(vp, "media_capture", None)
    if cap is not None and hasattr(cap, "isOpened") and cap.isOpened():
        if misc_helpers.is_gpu_backed_capture(cap) == prefer_gpu:
            return
        if prefer_gpu:
            from app.processors.video_utils.nv_video_codec import is_pynv_available

            if not is_pynv_available():
                return

    target_frame = max(0, int(main_window.videoSeekSlider.value()))
    if vp._reopen_video_capture(target_frame):
        vp._clear_single_frame_preview_caches()
        vp.refresh_video_codec_flags()
        backend = (
            "NVDEC (GPU)"
            if misc_helpers.is_gpu_backed_capture(vp.media_capture)
            else "OpenCV (CPU)"
        )
        print(f"[INFO] Video decoding switched to {backend}.")


def set_video_playback_fps(main_window: "MainWindow", set_video_fps=False):
    # print("Called set_video_playback_fps()")
    if set_video_fps and main_window.video_processor.media_capture:
        main_window.parameter_widgets["VideoPlaybackCustomFpsSlider"].set_value(
            main_window.video_processor.fps
        )


def toggle_virtualcam(main_window: "MainWindow", toggle_value=False):
    video_processor = main_window.video_processor
    if toggle_value:
        video_processor.enable_virtualcam()
    else:
        video_processor.disable_virtualcam()


def enable_virtualcam(main_window: "MainWindow", backend):
    # Only attempt to enable if the main toggle is actually checked
    if main_window.control.get("SendVirtCamFramesEnableToggle", False):
        print("[INFO] Backend: ", backend)
        main_window.video_processor.enable_virtualcam(backend=backend)


def handle_denoiser_state_change(
    main_window: "MainWindow",
    new_value_of_toggle_that_just_changed: bool,
    control_name_that_changed: str,
):
    """
    Manages loading/unloading of denoiser models (UNet, VAEs, KV Extractor) based on the
    overall state of all denoiser UI toggles. Models are loaded once if ANY denoiser pass
    is active and unloaded only when ALL passes are disabled.
    """

    # 1. Get the current state of all relevant toggles from the UI's control dictionary.
    old_before_enabled = main_window.control.get(
        "DenoiserUNetEnableBeforeRestorersToggle", False
    )
    old_after_first_enabled = main_window.control.get(
        "DenoiserAfterFirstRestorerToggle", False
    )
    old_after_enabled = main_window.control.get("DenoiserAfterRestorersToggle", False)
    old_exclusive_path_enabled = main_window.control.get(
        "UseReferenceExclusivePathToggle", False
    )

    # 2. Determine the *new* state of all toggles by applying the incoming change.
    is_now_before_enabled = (
        new_value_of_toggle_that_just_changed
        if control_name_that_changed == "DenoiserUNetEnableBeforeRestorersToggle"
        else old_before_enabled
    )
    is_now_after_first_enabled = (
        new_value_of_toggle_that_just_changed
        if control_name_that_changed == "DenoiserAfterFirstRestorerToggle"
        else old_after_first_enabled
    )
    is_now_after_enabled = (
        new_value_of_toggle_that_just_changed
        if control_name_that_changed == "DenoiserAfterRestorersToggle"
        else old_after_enabled
    )

    # state of the exclusive path toggle is now determined
    is_now_exclusive_path_enabled = (
        new_value_of_toggle_that_just_changed
        if control_name_that_changed == "UseReferenceExclusivePathToggle"
        else old_exclusive_path_enabled
    )

    # 3. Determine if ANY denoiser pass will be active after this change.
    any_denoiser_will_be_active = (
        is_now_before_enabled or is_now_after_first_enabled or is_now_after_enabled
    )

    # 4. Load or Unload models based on the correct final state.
    if any_denoiser_will_be_active:
        print(
            "[INFO] At least one denoiser pass is active. Ensuring UNet/VAEs are loaded."
        )
        main_window.models_processor.ensure_denoiser_models_loaded()

        # The KV Extractor is ONLY needed if a pass is active AND the exclusive path is enabled.
        if is_now_exclusive_path_enabled:
            print("[INFO] Exclusive path is active. Ensuring KV Extractor is loaded.")
            main_window.models_processor.ensure_kv_extractor_loaded()
        else:
            # If the exclusive path is off, but a denoiser is still on, unload ONLY the KV Extractor.
            print("[INFO] Exclusive path is inactive. Unloading KV Extractor.")
            main_window.models_processor.unload_kv_extractor()
    else:
        # If NO denoiser pass will be active, unload everything.
        print(
            "[INFO] All denoiser passes are inactive. Unloading all denoiser-related models."
        )
        main_window.models_processor.unload_denoiser_models()
        main_window.models_processor.unload_kv_extractor()

    # 5. Update UI visibility for the specific pass that was just toggled.
    # This part remains correct as it handles UI updates based on the specific toggle changed.
    pass_suffix_to_update = None
    if control_name_that_changed == "DenoiserUNetEnableBeforeRestorersToggle":
        pass_suffix_to_update = "Before"
    elif control_name_that_changed == "DenoiserAfterFirstRestorerToggle":
        pass_suffix_to_update = "AfterFirst"
    elif control_name_that_changed == "DenoiserAfterRestorersToggle":
        pass_suffix_to_update = "After"

    if pass_suffix_to_update:
        mode_combo_name = f"DenoiserModeSelection{pass_suffix_to_update}"
        mode_combo_widget = main_window.parameter_widgets.get(mode_combo_name)
        if mode_combo_widget:
            current_mode_text = mode_combo_widget.currentText()
            main_window.update_denoiser_controls_visibility_for_pass(
                pass_suffix_to_update, current_mode_text
            )

    # Frame refresh is handled by common_actions.update_control after this function returns.


def handle_hair_matting_state_change(main_window, new_value, control_name):
    """Release MODNet and FaceParser only when no face still requests them."""
    if not new_value:
        for name in ("MODNet", "FaceParser"):
            if not main_window.models_processor.is_model_active_in_ui(name):
                main_window.models_processor.unload_model(name)


def handle_face_mask_state_change(
    main_window: "MainWindow", new_value: bool, control_name: str
):
    """Loads or unloads a specific face mask model based on its toggle state."""
    mp = main_window.models_processor
    if control_name == "FaceParserEnableToggle":
        if new_value:
            bb = main_window.current_widget_parameters.get(
                "FaceParserBackboneSelection", "ResNet34"
            )
            if bb == "BiSeNet-18":
                mp.load_model("FaceParsingBiSeNet18")
            else:
                mp.load_model("FaceParser")
        else:
            mp.unload_model("FaceParsingBiSeNet18")
            if not mp.is_model_active_in_ui("FaceParser"):
                mp.unload_model("FaceParser")
        return

    model_map = {
        "OccluderEnableToggle": "Occluder",
        "DFLXSegEnableToggle": "XSeg",
        "PortraitMattingRVMEnableToggle": "RvmPortraitMatting",
        "U2NetSalientMaskEnableToggle": "U2NetpSalientSeg",
    }
    model_to_change = model_map.get(control_name)
    if not model_to_change:
        return

    if new_value:
        mp.load_model(model_to_change)
    else:
        mp.unload_model(model_to_change)


def apply_restorer_required_global_settings(
    main_window: "MainWindow", restorer_display_name: str
) -> None:
    """Aplica ajustes globales (p. ej. landmarks) exigidos por un tipo de restorer; registra en log si cambia algo."""
    from app.processors.models_data import RESTORER_REQUIRED_CONTROL_SETTINGS

    apply_required_global_settings(
        main_window,
        RESTORER_REQUIRED_CONTROL_SETTINGS.get(restorer_display_name),
        f"Restorer «{restorer_display_name}»",
    )


def apply_required_global_settings(
    main_window: "MainWindow", required: dict | None, label: str
) -> None:
    """Force global controls a feature depends on, and say so in the log and UI.

    Silently producing worse output because a prerequisite is off is the failure
    mode this avoids: MuseTalk's crop needs dense landmarks, and with landmark
    detection disabled it can only fall back to the detector box.
    """
    from app.ui.widgets.settings_layout_data import SETTINGS_LAYOUT_DATA

    if not required:
        return

    def _lookup_exec(control_name: str):
        for widgets in SETTINGS_LAYOUT_DATA.values():
            meta = widgets.get(control_name)
            if meta:
                return meta.get("exec_function"), list(
                    meta.get("exec_function_args", [])
                )
        return None, []

    priority = (
        "LandmarkDetectToggle",
        "LandmarkDetectModelSelection",
    )
    ordered_keys = [k for k in priority if k in required]
    ordered_keys.extend(k for k in required if k not in ordered_keys)

    applied_parts: list[str] = []
    for control_name in ordered_keys:
        want = required[control_name]
        cur = main_window.control.get(control_name)
        if cur == want:
            continue

        widget = main_window.parameter_widgets.get(control_name)
        if widget is not None:
            widget.blockSignals(True)
            try:
                if isinstance(widget, widget_components.ToggleButton):
                    widget.set_value(bool(want))
                elif isinstance(widget, widget_components.SelectionBox):
                    widget.set_value(str(want))
                else:
                    widget.set_value(want)
            finally:
                widget.blockSignals(False)
            if isinstance(widget, widget_components.ToggleButton):
                common_widget_actions.show_hide_related_widgets(
                    main_window, widget, control_name, None, None
                )

        ef, eargs = _lookup_exec(control_name)
        common_widget_actions.update_control(
            main_window,
            control_name,
            want,
            exec_function=ef,
            exec_function_args=eargs,
        )
        applied_parts.append(f"{control_name}={want!r}")

    if applied_parts:
        summary = ", ".join(applied_parts)
        print(f"[INFO] {label} requiere ajustes globales; aplicado: {summary}")
        from app.ui.widgets.actions import (
            preview_notification_actions as _preview_notify,
        )

        _preview_notify.show_preview_notification(
            main_window,
            f"Auto-set for {label}: {summary}",
            duration_ms=3200,
        )


def handle_restorer_state_change(
    main_window: "MainWindow", new_value: bool, control_name: str
):
    """Loads or unloads a specific face restorer model based on its toggle state."""
    if not isinstance(new_value, bool):
        print(
            f"[WARN] handle_restorer_state_change ignored non-boolean value "
            f"for {control_name!r}: {new_value!r}",
            flush=True,
        )
        return
    params = main_window.current_widget_parameters
    model_map = main_window.models_processor.face_restorers.model_map
    face_restorers_manager = main_window.models_processor.face_restorers

    model_type_key = None
    active_model_attr = None
    # Identify which slot is being changed and which is the "other" slot
    other_active_model_attr = None

    if control_name == "FaceRestorerEnableToggle":
        model_type_key = "FaceRestorerTypeSelection"
        active_model_attr = "active_model_slot1"
        other_active_model_attr = "active_model_slot2"
    elif control_name == "FaceRestorerEnable2Toggle":
        model_type_key = "FaceRestorerType2Selection"
        active_model_attr = "active_model_slot2"
        other_active_model_attr = "active_model_slot1"

    if not model_type_key:
        return

    model_type = params.get(model_type_key)
    model_to_change = model_map.get(model_type)

    if model_to_change:
        if new_value:
            # Check if the other slot is already using this model
            other_model = (
                getattr(face_restorers_manager, other_active_model_attr, None)
                if other_active_model_attr
                else None
            )
            if model_to_change == other_model:
                print(
                    f"[WARN] Model '{model_to_change}' is already loaded by the other restorer slot. Skipping redundant load."
                )
            elif not _skip_eager_ort_load_for_gpen_custom(main_window, model_to_change):
                main_window.models_processor.load_model(model_to_change)
            else:
                if model_to_change in _GFPGAN_ORT_MODELS:
                    print(
                        f"[INFO] Skipping eager ORT load for {model_to_change} "
                        "(GFPGANTorch on demand)."
                    )
                    _maybe_warm_gfpgan_torch_restorer(main_window, str(model_type))
                else:
                    print(
                        f"[INFO] Custom provider: skipping eager ORT load for {model_to_change} "
                        "(GPENTorch on demand)."
                    )

            if active_model_attr:
                setattr(
                    face_restorers_manager,
                    active_model_attr,
                    model_to_change,
                )
        else:
            # Check if the other slot is using this model before unloading
            other_model = (
                getattr(face_restorers_manager, other_active_model_attr, None)
                if other_active_model_attr
                else None
            )
            if (
                model_to_change != other_model
                and not face_restorers_manager.is_model_used_by_extra_slots(
                    model_to_change
                )
            ):
                main_window.models_processor.unload_model(model_to_change)
            else:
                print(
                    f"[WARN] Model '{model_to_change}' is still in use by the other restorer slot. Skipping unload."
                )
            if active_model_attr:
                setattr(face_restorers_manager, active_model_attr, None)

    video_processor = getattr(main_window, "video_processor", None)
    if video_processor is not None:
        video_processor.clear_restorer_infer_cache()

    if new_value and model_type:
        apply_restorer_required_global_settings(main_window, str(model_type))


def handle_model_selection_change(
    main_window: "MainWindow", new_model_type: str, control_name: str
):
    """Unloads the old model and loads the new one when a selection dropdown changes."""
    params = main_window.current_widget_parameters
    model_map = main_window.models_processor.face_restorers.model_map
    face_restorers_manager = main_window.models_processor.face_restorers

    is_enabled = False
    active_model_attr = None
    old_model_name = None
    other_active_model_attr = None

    if control_name == "FaceRestorerTypeSelection":
        is_enabled = params.get("FaceRestorerEnableToggle", False)
        active_model_attr = "active_model_slot1"
        old_model_name = face_restorers_manager.active_model_slot1
        other_active_model_attr = "active_model_slot2"
    elif control_name == "FaceRestorerType2Selection":
        is_enabled = params.get("FaceRestorerEnable2Toggle", False)
        active_model_attr = "active_model_slot2"
        old_model_name = face_restorers_manager.active_model_slot2
        other_active_model_attr = "active_model_slot1"

    new_model_name = model_map.get(new_model_type)

    # Get the model currently used by the other slot
    other_model = (
        getattr(face_restorers_manager, other_active_model_attr, None)
        if other_active_model_attr
        else None
    )

    # Unload the old model only if it's different from the new one AND not in use by the other slot.
    if (
        old_model_name
        and old_model_name != new_model_name
        and old_model_name != other_model
        and not face_restorers_manager.is_model_used_by_extra_slots(old_model_name)
    ):
        main_window.models_processor.unload_model(old_model_name)

    # If the enhancer is enabled, load the new model, but only if it's not already loaded by the other slot.
    if is_enabled and new_model_name:
        if new_model_name != other_model:
            if not _skip_eager_ort_load_for_gpen_custom(main_window, new_model_name):
                main_window.models_processor.load_model(new_model_name)
            else:
                if new_model_name in _GFPGAN_ORT_MODELS:
                    print(
                        f"[INFO] Skipping eager ORT load for {new_model_name} "
                        "(GFPGANTorch on demand)."
                    )
                    _maybe_warm_gfpgan_torch_restorer(main_window, str(new_model_type))
                else:
                    print(
                        f"[INFO] Custom provider: skipping eager ORT load for {new_model_name} "
                        "(GPENTorch on demand)."
                    )
        else:
            print(
                f"[WARN] Model '{new_model_name}' is already loaded by the other restorer slot. Skipping redundant load."
            )

        if active_model_attr:
            setattr(
                face_restorers_manager,
                active_model_attr,
                new_model_name,
            )
    elif active_model_attr:
        setattr(face_restorers_manager, active_model_attr, None)

    video_processor = getattr(main_window, "video_processor", None)
    if video_processor is not None:
        video_processor.clear_restorer_infer_cache()

    apply_restorer_required_global_settings(main_window, str(new_model_type))
    # update_parameter refreshes before this loader runs; re-preview once the
    # restorer session is ready so paused frames are not left on a stale crop.
    common_widget_actions.refresh_frame(main_window)


def handle_face_detailer_change(main_window: "MainWindow", new_value, control_name: str):
    """Release the detailer slot when disabled or its model selection changes."""
    from app.processors.face_detailer import DETAILER_RESTORER_SLOT_ID

    # update_control invokes callbacks before storing the new value. Model liveness
    # checks must see the new selection before deciding which sessions to release.
    main_window.control[control_name] = new_value
    main_window.models_processor.face_restorers.release_extra_slot(
        DETAILER_RESTORER_SLOT_ID
    )
    main_window.models_processor.purge_unused_restorers()


def handle_landmark_state_change(
    main_window: "MainWindow", new_value: bool, control_name: str
):
    """Loads/Unloads landmark models when the main toggle is changed."""
    models_processor = main_window.models_processor
    landmark_detectors = models_processor.face_landmark_detectors

    if not new_value:
        # Toggle is OFF: Unload all landmark models EXCEPT essential ones (like 203)
        print(
            "[INFO] Landmark detection disabled. Unloading non-essential landmark models."
        )
        landmark_detectors.unload_models(keep_essential=True)

        # Clear the state variable, *unless* the current model is the essential one
        MODEL_203_NAME = "FaceLandmark203"
        if landmark_detectors.current_landmark_model_name != MODEL_203_NAME:
            landmark_detectors.current_landmark_model_name = None
    else:
        # Toggle is ON: Load the currently selected model from the dropdown
        from app.processors.models_data import landmark_model_mapping

        current_selection = main_window.control.get(
            "LandmarkDetectModelSelection", "203"
        )
        model_to_load = landmark_model_mapping.get(str(current_selection))

        if model_to_load:
            print(
                f"[INFO] Landmark detection enabled. Loading selected model: {model_to_load}"
            )
            models_processor.load_model(model_to_load)
            with landmark_detectors._cache_lock:
                landmark_detectors.active_landmark_models.add(model_to_load)
            landmark_detectors.current_landmark_model_name = model_to_load


def handle_landmark_model_selection_change(
    main_window: "MainWindow", new_detect_mode: str, control_name: str
):
    """Unloads the old landmark model and loads the new one."""
    from app.processors.models_data import landmark_model_mapping

    is_enabled = main_window.control.get("LandmarkDetectToggle", False)
    new_model_name = landmark_model_mapping.get(new_detect_mode)

    if not new_model_name:
        return  # Invalid selection

    models_processor = main_window.models_processor
    landmark_detectors = models_processor.face_landmark_detectors

    old_model_name = landmark_detectors.current_landmark_model_name

    # Special case: Model 203 is used by Face Editor/Expression Restorer
    MODEL_203_NAME = "FaceLandmark203"

    # Unload the old model, IF it's different, AND it's not model 203
    if (
        old_model_name
        and old_model_name != new_model_name
        and old_model_name != MODEL_203_NAME
    ):
        print(f"[INFO] Unloading previously selected landmark model: {old_model_name}")
        models_processor.unload_model(old_model_name)
        with landmark_detectors._cache_lock:
            landmark_detectors.active_landmark_models.discard(old_model_name)

    # If the main toggle is enabled, load the new model
    if is_enabled:
        print(f"[INFO] Loading selected landmark model: {new_model_name}")
        models_processor.load_model(new_model_name)
        with landmark_detectors._cache_lock:
            landmark_detectors.active_landmark_models.add(new_model_name)

    # Update the state variable to remember the new model
    landmark_detectors.current_landmark_model_name = new_model_name


def sync_rife_preview_interpolation_model(main_window: "MainWindow") -> None:
    """Unload RIFE when Neural mode is off; never load here (avoids blocking app startup).

    Loading runs lazily on first interpolated preview frame in
    ``FrameEnhancers.run_rife_preview_interpolate`` so workspace restore and
    ``set_control_widgets_values`` do not freeze on ONNX download / TRT build.
    """
    fe = main_window.models_processor.frame_enhancers
    interp_on = bool(main_window.control.get("PreviewFrameGenEnableToggle", False))
    method = str(
        main_window.control.get("FrameInterpolationMethodSelection", "Linear (GPU)")
    )
    want = interp_on and method == "Neural (ONNX)"

    if not want:
        fe.unload_rife_preview_model()


def handle_preview_frame_interpolation_toggle(
    main_window: "MainWindow", new_value: bool, control_name: str
):
    """Frame Interpolation master toggle: sync RIFE session when using Neural mode."""
    sync_rife_preview_interpolation_model(main_window)
    from app.ui.widgets.actions import graphics_view_actions
    from app.ui.widgets.actions import preview_notification_actions as _preview_notify

    if not new_value:
        graphics_view_actions.restore_video_preview_raster_viewport(main_window)
        main_window.video_processor._smooth_decouple_stop_presenter()

    _preview_notify.show_frame_interpolation_state(main_window, bool(new_value))
    graphics_view_actions.update_preview_active_settings_overlay(main_window)


def handle_preview_interpolation_steps_per_frame_change(
    main_window: "MainWindow", _value: str, _control_name: str
) -> None:
    main_window.video_processor._smooth_decouple_refresh_presenter_rate()


def handle_frame_interpolation_method_change(
    main_window: "MainWindow", new_method: str, control_name: str
):
    """Switching Linear vs Neural: load or unload RIFE accordingly."""
    del control_name
    from app.ui.widgets.actions import graphics_view_actions

    sync_rife_preview_interpolation_model(main_window)
    if not graphics_view_actions.is_linear_preview_interpolation_method(new_method):
        graphics_view_actions.restore_video_preview_raster_viewport(main_window)
        main_window.video_processor._smooth_decouple_stop_presenter()
    graphics_view_actions.update_preview_active_settings_overlay(main_window)


def handle_preview_neural_interp_model_change(
    main_window: "MainWindow", new_value: str, control_name: str
):
    """Al cambiar el checkpoint RIFE, descargar sesiones para evitar mezclar motores TRT."""
    sync_rife_preview_interpolation_model(main_window)


def _exclusive_preview_spatial_upscale_off_other(
    main_window: "MainWindow", *, keep_fsr: bool
) -> None:
    """FSR1 y NIS no pueden estar activos a la vez: apaga el otro toggle y su widget."""
    other = "PreviewNisEnableToggle" if keep_fsr else "PreviewFsr1EnableToggle"
    if not main_window.control.get(other, False):
        return
    main_window.control[other] = False
    w = main_window.parameter_widgets.get(other)
    if w is not None:
        w.blockSignals(True)
        try:
            w.setChecked(False)
        finally:
            w.blockSignals(False)
        try:
            common_widget_actions.show_hide_related_widgets(
                main_window, w, other, None, None
            )
        except Exception:
            pass


def handle_preview_fsr1_toggle(
    main_window: "MainWindow", new_value: bool, control_name: str
) -> None:
    del control_name
    from app.ui.widgets.actions import graphics_view_actions

    if new_value:
        _exclusive_preview_spatial_upscale_off_other(main_window, keep_fsr=True)
        graphics_view_actions.ensure_video_preview_opengl_viewport(main_window)
    else:
        graphics_view_actions.restore_video_preview_raster_viewport(main_window)
    graphics_view_actions.update_preview_active_settings_overlay(main_window)


def handle_preview_fsr1_sharpness_change(
    main_window: "MainWindow", _value: object, _control_name: str
) -> None:
    from app.ui.widgets.actions import graphics_view_actions

    graphics_view_actions.bump_graphics_view_repaint(main_window, sync=True)


def handle_preview_fsr1_shaders_toggle(
    main_window: "MainWindow", _new_value: bool, _control_name: str
) -> None:
    from app.ui.widgets.actions import graphics_view_actions

    graphics_view_actions.bump_graphics_view_repaint(main_window, sync=True)
    graphics_view_actions.update_preview_active_settings_overlay(main_window)


def handle_preview_fsr1_source_scale_change(
    main_window: "MainWindow", _value: object, _control_name: str
) -> None:
    from app.ui.widgets.actions import graphics_view_actions

    graphics_view_actions.bump_graphics_view_repaint(main_window, sync=True)
    graphics_view_actions.update_preview_active_settings_overlay(main_window)


def handle_preview_nis_toggle(
    main_window: "MainWindow", new_value: bool, control_name: str
) -> None:
    del control_name
    from app.ui.widgets.actions import graphics_view_actions

    if (
        graphics_view_actions.preview_nis_debug_env()
        or graphics_view_actions.preview_gl_khr_debug_env()
    ):
        gpu = graphics_view_actions.preview_nis_gpu_display_enabled_with_toggle(
            main_window, new_value
        )
        print(
            f"[NIS] Ajuste UI: NIS preview {'ON' if new_value else 'OFF'}; "
            f"ruta GPU NVScaler con este estado={gpu} "
            f"(requiere vídeo, sin FSR1 ni linear blend ni virt. cam)",
            flush=True,
        )

    if new_value:
        _exclusive_preview_spatial_upscale_off_other(main_window, keep_fsr=False)
        graphics_view_actions.ensure_video_preview_opengl_viewport(main_window)
    else:
        graphics_view_actions.restore_video_preview_raster_viewport(main_window)
    graphics_view_actions.update_preview_active_settings_overlay(main_window)


def handle_preview_nis_sharpness_change(
    main_window: "MainWindow", _value: object, _control_name: str
) -> None:
    from app.ui.widgets.actions import graphics_view_actions

    graphics_view_actions.bump_graphics_view_repaint(main_window, sync=True)


def handle_preview_nis_shaders_toggle(
    main_window: "MainWindow", new_value: bool, _control_name: str
) -> None:
    from app.ui.widgets.actions import graphics_view_actions

    if (
        graphics_view_actions.preview_nis_debug_env()
        or graphics_view_actions.preview_gl_khr_debug_env()
    ):
        print(
            f"[NIS] «NIS shaders» → {bool(new_value)} "
            f"(False = solo blit, sin compute NVScaler)",
            flush=True,
        )

    graphics_view_actions.bump_graphics_view_repaint(main_window, sync=True)
    graphics_view_actions.update_preview_active_settings_overlay(main_window)


def handle_preview_nis_source_scale_change(
    main_window: "MainWindow", _value: object, _control_name: str
) -> None:
    from app.ui.widgets.actions import graphics_view_actions

    graphics_view_actions.bump_graphics_view_repaint(main_window, sync=True)
    graphics_view_actions.update_preview_active_settings_overlay(main_window)


def handle_face_parser_backbone_change(
    main_window: "MainWindow", new_backbone: str, control_name: str
):
    """Precarga el ONNX de parsing coherente con la espina dorsal elegida."""
    params = main_window.current_widget_parameters
    if not params.get("FaceParserEnableToggle", False):
        return
    mp = main_window.models_processor
    mp.unload_model("FaceParser")
    mp.unload_model("FaceParsingBiSeNet18")
    if new_backbone == "BiSeNet-18":
        mp.load_model("FaceParsingBiSeNet18")
    else:
        mp.load_model("FaceParser")


def handle_frame_enhancer_state_change(
    main_window: "MainWindow", new_value: bool, control_name: str
):
    """Loads or unloads the currently selected frame enhancer model."""
    frame_enhancers = main_window.models_processor.frame_enhancers

    if new_value:
        # Get the currently selected enhancer type from the UI controls
        enhancer_type = main_window.control.get("FrameEnhancerTypeSelection")
        if enhancer_type:
            model_to_load = frame_enhancers.model_map.get(enhancer_type)
            if model_to_load:
                # Load only the selected model
                main_window.models_processor.load_model(model_to_load)
                frame_enhancers.current_enhancer_model = model_to_load
    else:
        # Unload the currently active model
        frame_enhancers.unload_models()


def handle_enhancer_model_selection_change(
    main_window: "MainWindow", new_enhancer_type: str, control_name: str
):
    """Unloads the old enhancer model and loads the new one when the selection changes."""
    frame_enhancers = main_window.models_processor.frame_enhancers
    is_enabled = main_window.control.get("FrameEnhancerEnableToggle", False)

    # Get the actual ONNX model name from the user-friendly type
    new_model_name = frame_enhancers.model_map.get(new_enhancer_type)
    old_model_name = frame_enhancers.current_enhancer_model

    # Unload the old model if it's different from the new one
    if old_model_name and old_model_name != new_model_name:
        main_window.models_processor.unload_model(old_model_name)

    # If the enhancer is enabled, load the new model
    if is_enabled and new_model_name:
        main_window.models_processor.load_model(new_model_name)
        frame_enhancers.current_enhancer_model = new_model_name
    else:
        # If disabled, just ensure the current model is cleared
        frame_enhancers.current_enhancer_model = new_model_name


def _any_face_parameter_enabled(main_window: "MainWindow", parameter_name: str) -> bool:
    """True if any target-face parameter set has *parameter_name* enabled."""
    params_map = getattr(main_window, "parameters", None) or {}
    for params in params_map.values():
        if isinstance(params, dict) and params.get(parameter_name, False):
            return True
    cwp = getattr(main_window, "current_widget_parameters", None)
    return isinstance(cwp, dict) and bool(cwp.get(parameter_name, False))


def _any_liveportrait_feature_active(main_window: "MainWindow") -> bool:
    """True if any UI path still needs LivePortrait models loaded."""
    if main_window.editFacesButton.isChecked() and _any_face_parameter_enabled(
        main_window, "FaceEditorEnableToggle"
    ):
        return True
    for toggle_name in (
        "FaceExpressionEnableBothToggle",
        "AutoMouthExpressionEnableToggle",
        "FaceMakeupEnableToggle",
        "HairMakeupEnableToggle",
        "EyeBrowsMakeupEnableToggle",
        "LipsMakeupEnableToggle",
    ):
        if _any_face_parameter_enabled(main_window, toggle_name):
            return True
    return False


def _check_and_manage_face_editor_models(main_window: "MainWindow"):
    """
    Central function to load/unload FaceEditor (LivePortrait) models
    based on the state of BOTH UI controls.
    """
    models_processor = main_window.models_processor

    any_editor_feature_active = _any_liveportrait_feature_active(main_window)

    # The PerformRecast ("Recast" mode) models are tracked separately because
    # they are not part of the LivePortrait face-editor group.
    recast_loaded = any(
        models_processor.models.get(m) is not None
        for m in models_processor.perform_recast.model_group
    )

    # Check resident ONNX/TRT sessions, not only the editor-type bookkeeping flag.
    models_are_currently_loaded = (
        models_processor.face_editors.are_models_loaded() or recast_loaded
    )

    if any_editor_feature_active and not models_are_currently_loaded:
        # A feature is ON, but models are OFF.
        # We don't need to do anything here. The lazy-loader in
        # FrameWorker/FaceEditors will load them on first use.
        print(
            "[INFO] Face Editor/Expression Restorer is active. Models will be lazy-loaded on use."
        )
        pass
    elif not any_editor_feature_active and models_are_currently_loaded:
        # NO feature is ON, but models *are* loaded. Unload them.
        print(
            "[INFO] Face Editor and Expression Restorer are inactive. Unloading LivePortrait models."
        )
        models_processor.unload_face_editor_models()
        if recast_loaded:
            models_processor.unload_perform_recast_models()


def handle_face_editor_button_click(main_window: "MainWindow"):
    """Called when the 'Edit Faces' button is clicked."""
    # This function is called by the button click signal.
    # We just need to check the overall state.
    _check_and_manage_face_editor_models(main_window)


def handle_face_editor_enable_toggle_change(
    main_window: "MainWindow", new_value: bool, control_name: str
):
    """Called when the 'FaceEditorEnableToggle' parameter changes.

    Turning this off (independent of the editFacesButton click) can drop
    LivePortrait to fully inactive; re-run the shared check so the models
    get unloaded in that case instead of only on the button click.
    """
    del new_value, control_name
    _check_and_manage_face_editor_models(main_window)


def handle_face_expression_toggle_change(
    main_window: "MainWindow", new_value: bool, control_name: str
):
    """Called when the 'FaceExpressionEnableBothToggle' parameter changes."""
    # This function is called by the parameter change.
    # We just need to check the overall state.
    _check_and_manage_face_editor_models(main_window)


def _set_parameter_toggle_state(
    main_window: "MainWindow", parameter_name: str, value: bool
) -> bool:
    widget = main_window.parameter_widgets.get(parameter_name)
    if widget is None or widget.isChecked() == value:
        return False

    widget.blockSignals(True)
    widget.setChecked(value)
    widget.blockSignals(False)

    common_widget_actions.update_parameter(
        main_window,
        parameter_name,
        value,
        enable_refresh_frame=False,
    )
    common_widget_actions.show_hide_related_widgets(
        main_window,
        widget,
        parameter_name,
    )
    return True


def handle_face_expression_eye_blend_toggle(
    main_window: "MainWindow", new_value: bool, control_name: str
) -> None:
    """
    Keeps the Relative Lids + Retargeted Gaze eye mode in a valid state.

    - Enabling the combined eye mode auto-enables Relative Position and
      Retargeting Eyes.
    - Disabling either dependency auto-disables the combined eye mode.
    """
    stable_toggle = "FaceExpressionStableGazeEyesToggle"
    relative_toggle = "FaceExpressionRelativeEyesToggle"
    retarget_toggle = "FaceExpressionRetargetingEyesBothEnableToggle"
    changed_dependency_state = False

    if control_name == stable_toggle and new_value:
        changed_dependency_state |= _set_parameter_toggle_state(
            main_window, relative_toggle, True
        )
        changed_dependency_state |= _set_parameter_toggle_state(
            main_window, retarget_toggle, True
        )
    elif control_name in {relative_toggle, retarget_toggle} and not new_value:
        changed_dependency_state |= _set_parameter_toggle_state(
            main_window, stable_toggle, False
        )

    if changed_dependency_state:
        common_widget_actions.refresh_frame(main_window)


def apply_face_reaging(main_window: "MainWindow", *_args) -> None:
    """Apply age transformation to the assigned input face for the selected target face.

    Re-computes ArcFace embeddings (and optionally the denoiser KV map) from the
    age-transformed face image, storing the results on the target face button so
    frame_worker can use them when FaceReagingEnableToggle is active.
    """
    # Guard: do nothing if Swap Faces is not active
    if not main_window.swapfacesButton.isChecked():
        return

    target_face = main_window.cur_selected_target_face_button
    if not target_face:
        return

    face_id = target_face.face_id
    params: Any = main_window.parameters.get(face_id, {})

    # Guard: do nothing if the toggle is currently disabled
    if not params.get("FaceReagingEnableToggle", False):
        return

    if not target_face.assigned_input_faces:
        print(
            "[WARN] apply_face_reaging: No input face assigned to the selected target face."
        )
        return
    source_age = int(params.get("FaceReagingSourceAgeSlider", 25))
    target_age_val = int(params.get("FaceReagingTargetAgeSlider", 70))

    first_input_id = list(target_face.assigned_input_faces.keys())[0]
    input_face_button = main_window.input_faces.get(first_input_id)
    if input_face_button is None:
        print("[WARN] apply_face_reaging: Input face button not found.")
        return

    cropped_face_bgr = input_face_button.cropped_face
    if cropped_face_bgr is None or cropped_face_bgr.size == 0:
        print("[WARN] apply_face_reaging: Input face has no cropped image.")
        return

    try:
        models_processor = main_window.models_processor

        # BGR numpy → RGB CHW uint8 tensor
        face_rgb_np = misc_helpers.bgr_uint8_to_rgb_contiguous(cropped_face_bgr)
        face_chw = torch.from_numpy(face_rgb_np).permute(2, 0, 1)  # CHW uint8

        # Ensure 512 × 512
        if face_chw.shape[1] != 512 or face_chw.shape[2] != 512:
            face_chw = v2.Resize((512, 512), antialias=False)(face_chw)

        # Run re-aging
        aged_chw = models_processor.face_reaging.apply_reaging(
            face_chw, source_age, target_age_val
        )  # CHW uint8 RGB

        # Move to the device for recognition
        aged_chw_dev = aged_chw.to(models_processor.device)

        # Approximate 5-point keypoints for the 512 × 512 face crop
        h, w = aged_chw.shape[1], aged_chw.shape[2]
        approx_kps_5 = np.array(
            [
                [w * 0.3, h * 0.40],  # left eye
                [w * 0.7, h * 0.40],  # right eye
                [w * 0.5, h * 0.55],  # nose
                [w * 0.35, h * 0.70],  # left mouth corner
                [w * 0.65, h * 0.70],  # right mouth corner
            ],
            dtype=np.float32,
        )

        similarity_type = str("Auto")

        # Determine which arcface models to recompute. Filter strictly to known
        # arcface model names so that non-model keys (e.g. "kps_5") that may also
        # live inside assigned_input_embedding are never passed to run_recognize_direct.
        # Local import kept to prevent circular dependency with models_data
        from app.processors.models_data import arcface_mapping_model_dict

        _valid_arcface_models: set = set(arcface_mapping_model_dict.values())

        # Guard against None / empty assigned_input_embedding
        _assigned = target_face.assigned_input_embedding
        models_to_compute = (
            (set(_assigned.keys()) & _valid_arcface_models) if _assigned else set()
        )
        if not models_to_compute:
            models_to_compute = _valid_arcface_models

        aged_embeddings = {}
        for arcface_model in models_to_compute:
            try:
                embedding, _ = models_processor.run_recognize_direct(
                    aged_chw_dev, approx_kps_5, similarity_type, arcface_model
                )
                if embedding is not None and embedding.size > 0:
                    aged_embeddings[arcface_model] = embedding
            except Exception as e_emb:
                print(
                    f"[WARN] apply_face_reaging: embedding for '{arcface_model}' failed: {e_emb}"
                )

        target_face.aged_input_embedding = aged_embeddings

        # Recompute KV map if denoiser is active
        control = main_window.control
        denoiser_on = (
            control.get("DenoiserUNetEnableBeforeRestorersToggle", False)
            or control.get("DenoiserAfterFirstRestorerToggle", False)
            or control.get("DenoiserAfterRestorersToggle", False)
        )
        if denoiser_on:
            try:
                aged_hwc = aged_chw.permute(1, 2, 0).cpu().numpy()
                pil_img = Image.fromarray(aged_hwc)
                with models_processor.kv_extraction_lock:
                    kv_map = models_processor.get_kv_map_for_face(pil_img)
                target_face.aged_kv_map = kv_map
            except Exception as e_kv:
                print(f"[ERROR] apply_face_reaging: KV map extraction failed: {e_kv}")
                target_face.aged_kv_map = None
        else:
            target_face.aged_kv_map = None

        print(
            f"[INFO] apply_face_reaging: Applied (source={source_age}, target={target_age_val}) "
            f"for face {face_id}. Embeddings computed for: {list(aged_embeddings.keys())}"
        )

        common_widget_actions.refresh_frame(main_window)

    except Exception as exc:
        print(f"[ERROR] apply_face_reaging: {exc}")
        traceback.print_exc()


def update_video_slider_step(main_window: "MainWindow", new_step) -> None:
    """Updates the video slider step size dynamically from the settings slider."""
    if hasattr(main_window, "videoSeekSlider"):
        step_val = int(new_step)
        main_window.videoSeekSlider.setSingleStep(step_val)
        main_window.videoSeekSlider.setPageStep(step_val)


def handle_face_reaging_toggle_change(
    main_window: "MainWindow", new_value: bool
) -> None:
    """Clear aged embedding/KV map when Face Re-Aging toggle is disabled.

    When the toggle is turned off the original (non-aged) embedding and KV map
    should be used immediately, so we wipe the cached aged data and refresh.
    """
    if new_value:
        # Toggle just enabled — user still needs to press Apply, nothing to clear.
        return
    target_face = main_window.cur_selected_target_face_button
    if not target_face:
        return
    target_face.aged_input_embedding = {}
    target_face.aged_kv_map = None
    common_widget_actions.refresh_frame(main_window)


def handle_auto_mouth_toggle(main_window: "MainWindow", new_value: bool) -> None:
    """Called when AutoMouthExpressionEnableToggle changes.

    When enabled, prints a one-time status message. The actual detection model
    is loaded lazily on the first processed frame. When disabled, the detector
    is released immediately rather than waiting for a full VRAM clear.
    """
    from app.processors.mouth_action_detector import MouthActionDetector

    if not new_value:
        MouthActionDetector.unload()
        print("[INFO] Auto Mouth Expression disabled. Mouth action detector unloaded.")
        return

    detector = MouthActionDetector.get()
    if not detector.available:
        err = detector.load_error or "unknown error"
        print(f"[WARN] Auto Mouth Expression: detector unavailable — {err}")
    else:
        print("[INFO] Auto Mouth Expression enabled. Mouth action detector ready.")


PERFORMANCE_PRESET_CUSTOM = "Custom (no preset)"
PERFORMANCE_PRESET_AGGRESSIVE = (
    "High FPS — 720p input, interval 3, det 416, Inswapper 128"
)
PERFORMANCE_PRESET_MULTI_720 = "Multi-face @ 720p — ArcFace cap + match boost"
PERFORMANCE_PRESET_SINGLE_1080 = "Single face @ 1080p — quality"
PERFORMANCE_PRESET_BALANCED = "Balanced — 1080p resize, interval 2"
PERFORMANCE_PRESET_LIGHT = "Light — 540p, interval 4, tight ArcFace"
PERFORMANCE_PRESET_WEBCAM_LOW_LATENCY = (
    "Webcam / baja latencia — 480p, det 1, Inswapper 128, ArcFace mínimo"
)

# Back-compat for any external reference
_FPS_PRESET_CUSTOM = PERFORMANCE_PRESET_CUSTOM
_FPS_AGGRESSIVE_PRESET_LABEL = PERFORMANCE_PRESET_AGGRESSIVE


def _performance_preset_reset_combo(main_window: "MainWindow") -> None:
    ca = common_widget_actions
    main_window.control["PerformancePresetSelection"] = PERFORMANCE_PRESET_CUSTOM
    pre = main_window.parameter_widgets.get("PerformancePresetSelection")
    if pre:
        pre.blockSignals(True)
        ca._set_single_widget_value(pre, PERFORMANCE_PRESET_CUSTOM)
        pre.blockSignals(False)


def _apply_inswapper128_resolution_128(main_window: "MainWindow") -> None:
    ca = common_widget_actions
    if main_window.video_processor.processing:
        with main_window.video_processor.state_lock:
            fp = main_window.video_processor.feeder_parameters
            if fp:
                for _fid, p in fp.items():
                    if (
                        isinstance(p, dict)
                        and p.get("SwapModelSelection") == "Inswapper128"
                    ):
                        p["SwapperResSelection"] = "128"

    for _fid, params in list(main_window.parameters.items()):
        if (
            isinstance(params, dict)
            and params.get("SwapModelSelection") == "Inswapper128"
        ):
            params["SwapperResSelection"] = "128"

    if (
        isinstance(main_window.default_parameters, dict)
        and main_window.default_parameters.get("SwapModelSelection") == "Inswapper128"
    ):
        main_window.default_parameters["SwapperResSelection"] = "128"

    if isinstance(main_window.current_widget_parameters, dict):
        if (
            main_window.current_widget_parameters.get("SwapModelSelection")
            == "Inswapper128"
        ):
            main_window.current_widget_parameters["SwapperResSelection"] = "128"

    sw = main_window.parameter_widgets.get("SwapperResSelection")
    if sw:
        sw.enable_refresh_frame = False
        ca._set_single_widget_value(sw, "128")
        sw.enable_refresh_frame = True


def _apply_performance_control_bundle(
    main_window: "MainWindow",
    updates: dict[str, Any],
    *,
    log_message: str,
    apply_finish: bool = True,
) -> None:
    """Apply control dict, sync feeder keys that exist, refresh related toggle visibility."""
    ca = common_widget_actions
    prev_batch = getattr(main_window, "_batch_update_in_progress", False)
    main_window._batch_update_in_progress = True
    try:
        for key, val in updates.items():
            main_window.control[key] = val

        if main_window.video_processor.processing:
            with main_window.video_processor.state_lock:
                fc = main_window.video_processor.feeder_control
                if fc:
                    for key, val in updates.items():
                        if key in fc:
                            fc[key] = val

        for key, val in updates.items():
            w = main_window.parameter_widgets.get(key)
            if w:
                w.enable_refresh_frame = False
                try:
                    ca._set_single_widget_value(w, val)
                finally:
                    w.enable_refresh_frame = True

        for key in updates:
            w = main_window.parameter_widgets.get(key)
            if isinstance(w, widget_components.ToggleButton):
                common_widget_actions.show_hide_related_widgets(
                    main_window, w, key, None, None
                )
    finally:
        main_window._batch_update_in_progress = prev_batch

    if not apply_finish:
        return

    print(f"[INFO] Performance preset: {log_message}", flush=True)
    common_widget_actions.refresh_frame(main_window)
    QtCore.QTimer.singleShot(0, lambda: _performance_preset_reset_combo(main_window))


def apply_performance_preset_selection(main_window: "MainWindow", value: str) -> None:
    """Settings → General: apply bundled performance / recognition options."""
    if value == PERFORMANCE_PRESET_CUSTOM:
        return

    if value == PERFORMANCE_PRESET_AGGRESSIVE:
        _apply_performance_control_bundle(
            main_window,
            {
                "GlobalInputResizeToggle": True,
                "GlobalInputResizeSizeSelection": "720p",
                "FaceDetectionIntervalSlider": 3,
                "DetectorInternalSizeSelection": "416",
            },
            log_message="",
            apply_finish=False,
        )
        _apply_inswapper128_resolution_128(main_window)
        print(
            "[INFO] Performance preset: 720p resize, interval 3, detector 416, "
            "Inswapper 128 where applicable. Compare with VISIOMASTER_PERF_BUNDLE=1.",
            flush=True,
        )
        common_widget_actions.refresh_frame(main_window)
        QtCore.QTimer.singleShot(
            0, lambda: _performance_preset_reset_combo(main_window)
        )
        return

    if value == PERFORMANCE_PRESET_WEBCAM_LOW_LATENCY:
        _apply_performance_control_bundle(
            main_window,
            {
                "GlobalInputResizeToggle": True,
                "GlobalInputResizeSizeSelection": "480p",
                "FaceDetectionIntervalSlider": 1,
                "DetectorInternalSizeSelection": "320",
                "ArcFaceBatchInferenceToggle": True,
                "PerformanceRecognitionMaxArcFacePerFrameSlider": 2,
                "PerformanceRecognitionLazyArcFaceIntervalSlider": 12,
                "PerformanceArcFaceCenterBiasSlider": 45,
                "PerformanceArcFaceMatchedTrackBoostSlider": 50,
                "PerformanceRecognitionMatchedTrackMemorySlider": 64,
                "PerformanceMatchedTrackArcfaceStrideSlider": 4,
                "PerformanceSceneCutArcFaceRefreshEnableToggle": True,
            },
            log_message="",
            apply_finish=False,
        )
        _apply_inswapper128_resolution_128(main_window)
        print(
            "[INFO] Performance preset: webcam / baja latencia — 480p, detección cada frame, "
            "detector 320, tope 2 ArcFace, lazy 12, Inswapper 128 donde aplique.",
            flush=True,
        )
        common_widget_actions.refresh_frame(main_window)
        QtCore.QTimer.singleShot(
            0, lambda: _performance_preset_reset_combo(main_window)
        )
        return

    _bundles: dict[str, tuple[dict[str, Any], str]] = {
        PERFORMANCE_PRESET_MULTI_720: (
            {
                "GlobalInputResizeToggle": True,
                "GlobalInputResizeSizeSelection": "720p",
                "FaceDetectionIntervalSlider": 2,
                "DetectorInternalSizeSelection": "416",
                "ArcFaceBatchInferenceToggle": True,
                "PerformanceRecognitionMaxArcFacePerFrameSlider": 4,
                "PerformanceRecognitionLazyArcFaceIntervalSlider": 6,
                "PerformanceArcFaceCenterBiasSlider": 35,
                "PerformanceArcFaceMatchedTrackBoostSlider": 45,
                "PerformanceRecognitionMatchedTrackMemorySlider": 56,
                "PerformanceMatchedTrackArcfaceStrideSlider": 3,
                "PerformanceSceneCutArcFaceRefreshEnableToggle": True,
            },
            "multi-face 720p: cap 4 ArcFace, lazy 6, center+match boost, matched stride 3, scene-cut refresh on.",
        ),
        PERFORMANCE_PRESET_SINGLE_1080: (
            {
                "GlobalInputResizeToggle": True,
                "GlobalInputResizeSizeSelection": "1080p",
                "FaceDetectionIntervalSlider": 1,
                "DetectorInternalSizeSelection": "512",
                "ArcFaceBatchInferenceToggle": True,
                "PerformanceRecognitionMaxArcFacePerFrameSlider": 0,
                "PerformanceRecognitionLazyArcFaceIntervalSlider": 8,
                "PerformanceArcFaceCenterBiasSlider": 0,
                "PerformanceArcFaceMatchedTrackBoostSlider": 0,
                "PerformanceRecognitionMatchedTrackMemorySlider": 48,
                "PerformanceMatchedTrackArcfaceStrideSlider": 1,
                "PerformanceSceneCutArcFaceRefreshEnableToggle": True,
            },
            "single face 1080p: all ArcFace (cap 0), lazy 8, no cap boost, stride off.",
        ),
        PERFORMANCE_PRESET_BALANCED: (
            {
                "GlobalInputResizeToggle": True,
                "GlobalInputResizeSizeSelection": "1080p",
                "FaceDetectionIntervalSlider": 2,
                "DetectorInternalSizeSelection": "512",
                "ArcFaceBatchInferenceToggle": True,
                "PerformanceRecognitionMaxArcFacePerFrameSlider": 0,
                "PerformanceRecognitionLazyArcFaceIntervalSlider": 4,
                "PerformanceArcFaceCenterBiasSlider": 20,
                "PerformanceArcFaceMatchedTrackBoostSlider": 25,
                "PerformanceRecognitionMatchedTrackMemorySlider": 48,
                "PerformanceMatchedTrackArcfaceStrideSlider": 1,
                "PerformanceSceneCutArcFaceRefreshEnableToggle": True,
            },
            "balanced 1080p: interval 2, lazy 4, mild center+match boost.",
        ),
        PERFORMANCE_PRESET_LIGHT: (
            {
                "GlobalInputResizeToggle": True,
                "GlobalInputResizeSizeSelection": "540p",
                "FaceDetectionIntervalSlider": 4,
                "DetectorInternalSizeSelection": "320",
                "ArcFaceBatchInferenceToggle": True,
                "PerformanceRecognitionMaxArcFacePerFrameSlider": 3,
                "PerformanceRecognitionLazyArcFaceIntervalSlider": 8,
                "PerformanceArcFaceCenterBiasSlider": 30,
                "PerformanceArcFaceMatchedTrackBoostSlider": 40,
                "PerformanceRecognitionMatchedTrackMemorySlider": 48,
                "PerformanceMatchedTrackArcfaceStrideSlider": 2,
                "PerformanceSceneCutArcFaceRefreshEnableToggle": True,
            },
            "light 540p: interval 4, det 320, ArcFace cap 3, lazy 8, stride 2.",
        ),
    }

    entry = _bundles.get(value)
    if entry is None:
        return
    bundle, msg = entry
    _apply_performance_control_bundle(main_window, bundle, log_message=msg)


def apply_fps_aggressive_preset(main_window: "MainWindow", value: str) -> None:
    """Deprecated: use apply_performance_preset_selection."""
    apply_performance_preset_selection(main_window, value)


def start_screen_capture_region_picker(main_window: "MainWindow"):
    """
    Fullscreen overlay: user drags a rectangle; updates custom region controls.
    """
    from app.helpers.screen_capture import mss_available
    from app.ui.widgets.screen_region_overlay import ScreenRegionPickerOverlay

    if not mss_available():
        QtWidgets.QMessageBox.warning(
            main_window,
            "Captura de pantalla",
            "Falta la librería mss; no se puede elegir una región.",
        )
        return

    overlay = ScreenRegionPickerOverlay(None)

    def apply_rect(left: int, top: int, width: int, height: int) -> None:
        s = f"{left},{top},{width},{height}"
        main_window.control["ScreenCaptureRegionRectText"] = s
        main_window.control["ScreenCaptureRegionRect"] = s
        tw = main_window.parameter_widgets.get("ScreenCaptureRegionRectText")
        if tw is not None:
            tw.blockSignals(True)
            tw.setText(s)
            tw.blockSignals(False)
        mode = main_window.parameter_widgets.get("ScreenCaptureRegionModeSelection")
        main_window.control["ScreenCaptureRegionModeSelection"] = "Custom region"
        if mode is not None:
            mode.blockSignals(True)
            mode.setCurrentText("Custom region")
            mode.blockSignals(False)
            common_widget_actions.show_hide_related_widgets(
                main_window, mode, "ScreenCaptureRegionModeSelection"
            )
        common_widget_actions.refresh_frame(main_window)
        overlay.deleteLater()

    def on_cancel() -> None:
        overlay.deleteLater()

    overlay.region_chosen.connect(apply_rect)
    overlay.cancelled.connect(on_cancel)
    overlay.show()


# MuseTalk crops from the 68 face landmarks: jaw to jaw, ending at the chin,
# centred on the nose bridge. With landmark detection off the pipeline only
# yields 5 points, whose extent stops at the mouth corners, so the crop would
# fall back to the detector box and the model would return the small, generic
# mouth this framing exists to avoid. "68" is requested rather than the denser
# default because it is the scheme upstream indexes, making the crop exact.
MUSETALK_REQUIRED_CONTROL_SETTINGS = {
    "LandmarkDetectToggle": True,
    "LandmarkDetectModelSelection": "68",
}

# The fast path: 106 costs a fraction of 2dfan4 (measured 1.4 ms vs 26 ms per
# face on a 5070 Ti) and the framing re-indexes it to iBUG-68, so the crop keeps
# the exact bridge instead of the interpolated one other schemes fall back to.
MUSETALK_FAST_LANDMARK_CONTROL_SETTINGS = {
    "LandmarkDetectToggle": True,
    "LandmarkDetectModelSelection": "106",
}


def musetalk_required_control_settings(main_window: "MainWindow") -> dict:
    """Which landmark scheme MuseTalk asks for, per the fast-landmarks toggle."""
    if bool(main_window.control.get("MuseTalkFastLandmarksToggle", False)):
        return dict(MUSETALK_FAST_LANDMARK_CONTROL_SETTINGS)
    return dict(MUSETALK_REQUIRED_CONTROL_SETTINGS)


def _musetalk_last_error(main_window: "MainWindow") -> str:
    """Best available load-failure text from the engine (or a generic fallback)."""
    engine = getattr(main_window.models_processor, "musetalk_engine", None)
    detail = getattr(engine, "_last_error", None) if engine is not None else None
    if detail:
        return str(detail)
    return (
        "MuseTalk could not load. Run the launcher's "
        "'Check / Update Dependencies' and 'Check / Update Models'."
    )


def _warn_musetalk_load_failed(
    main_window: "MainWindow", *, title: str = "MuseTalk Lip-Sync"
) -> None:
    """Print and show a dialog with the concrete weights/deps failure."""
    message = _musetalk_last_error(main_window)
    print(f"[WARN] {message}")
    try:
        if isinstance(main_window, QtWidgets.QWidget):
            QtWidgets.QMessageBox.warning(main_window, title, message)
    except Exception:
        # Headless / tests: console warning is enough.
        pass


def handle_musetalk_toggle_change(
    main_window: "MainWindow", new_value: Any = None, *_, **__
) -> None:
    """Load/unload MuseTalk when the lip-sync toggle changes. Never raises.

    ``update_control`` runs exec functions *before* storing the new value, so the
    toggle state comes from ``new_value``; reading the control here would give
    the previous one.
    """
    try:
        enabled = (
            bool(main_window.control.get("MuseTalkEnableToggle", False))
            if new_value is None
            else bool(new_value)
        )
        mp = main_window.models_processor
        if enabled:
            if not mp.ensure_musetalk_loaded():
                _warn_musetalk_load_failed(main_window)
                return
            apply_required_global_settings(
                main_window,
                musetalk_required_control_settings(main_window),
                "MuseTalk lip-sync",
            )
            _prepare_musetalk_audio(main_window)
        else:
            mp.unload_musetalk()
    except Exception as e:
        print(f"[WARN] MuseTalk toggle handler failed: {e}")


def handle_musetalk_fast_landmarks_change(
    main_window: "MainWindow", new_value: Any = None, *_, **__
) -> None:
    """Switch the forced landmark scheme between 106 (fast) and 68 (exact).

    ``update_control`` runs exec functions before storing the new value, so the
    desired state comes from ``new_value``.
    """
    try:
        if not bool(main_window.control.get("MuseTalkEnableToggle", False)):
            return
        fast = (
            bool(main_window.control.get("MuseTalkFastLandmarksToggle", False))
            if new_value is None
            else bool(new_value)
        )
        required = (
            MUSETALK_FAST_LANDMARK_CONTROL_SETTINGS
            if fast
            else MUSETALK_REQUIRED_CONTROL_SETTINGS
        )
        apply_required_global_settings(main_window, dict(required), "MuseTalk lip-sync")
    except Exception as e:
        print(f"[WARN] MuseTalk fast-landmarks toggle failed: {e}")


def handle_musetalk_compile_change(
    main_window: "MainWindow", new_value: Any = None, *_, **__
) -> None:
    """Apply Settings → MuseTalk torch.compile; reload if lip-sync is already on.

    ``update_control`` runs this *before* writing the new value into
    ``main_window.control``, so the desired state comes from ``new_value`` and is
    passed explicitly into ``ensure_musetalk_loaded(compile=...)``. Env
    ``VISOFUSION_MUSETALK_COMPILE`` still wins when set.
    """
    try:
        from app.processors.pytorch_extras.musetalk import musetalk_compile_enabled

        want_ui = (
            bool(main_window.control.get("MuseTalkCompileToggle", False))
            if new_value is None
            else bool(new_value)
        )
        want = musetalk_compile_enabled({"MuseTalkCompileToggle": want_ui})
        if not bool(main_window.control.get("MuseTalkEnableToggle", False)):
            return
        mp = main_window.models_processor
        engine = getattr(mp, "musetalk_engine", None)
        if engine is not None and getattr(engine, "is_loaded", False):
            if bool(getattr(engine, "_compiled", False)) == want:
                return
            print("[INFO] MuseTalk: reloading to apply torch.compile setting...")
            mp.unload_musetalk()
        if not mp.ensure_musetalk_loaded(compile=want):
            _warn_musetalk_load_failed(
                main_window, title="MuseTalk torch.compile"
            )
            return
        _prepare_musetalk_audio(main_window)
    except Exception as e:
        print(f"[WARN] MuseTalk compile toggle failed: {e}")


def handle_musetalk_audio_change(
    main_window: "MainWindow", new_value: Any = None, control_name: str = "", *_, **__
) -> None:
    """Re-prepare Whisper chunks when audio source/path changes.

    The changed key is still holding its previous value in ``main_window.control``
    at this point, so it is overridden with ``new_value``.
    """
    try:
        if not bool(main_window.control.get("MuseTalkEnableToggle", False)):
            return
        override: dict[str, str] = {}
        if new_value is not None:
            if control_name == "MuseTalkAudioSourceSelection":
                override["source"] = str(new_value)
            elif control_name == "MuseTalkAudioPathText":
                override["audio_path"] = str(new_value)
                # Filling in a path is a clear intent to dub, but the path alone
                # changes nothing while the source still says 'Video track'.
                source = str(
                    main_window.control.get(
                        "MuseTalkAudioSourceSelection", "Video track"
                    )
                )
                if str(new_value).strip() and source != "External file":
                    print(
                        "[WARN] MuseTalk: external audio path set but Audio source is "
                        f"'{source}'. Set it to 'External file' or the path is ignored."
                    )
        _prepare_musetalk_audio(main_window, **override)
    except Exception as e:
        print(f"[WARN] MuseTalk audio change handler failed: {e}")


def reload_musetalk_if_enabled(main_window: "MainWindow") -> None:
    """Bring lip-sync back after a VRAM flush. No-op when the toggle is off.

    ``clear_gpu_memory`` releases the engine *and* its prepared audio, so the
    toggle would keep claiming lip-sync is on while every frame passed through
    untouched. Reloading here keeps the toggle the single source of truth.
    """
    try:
        if not bool(main_window.control.get("MuseTalkEnableToggle", False)):
            return
        print("[INFO] MuseTalk: reloading after VRAM flush...")
        if not main_window.models_processor.ensure_musetalk_loaded():
            print(
                f"[WARN] MuseTalk could not be reloaded; lip-sync stays off. "
                f"{_musetalk_last_error(main_window)}"
            )
            return
        _prepare_musetalk_audio(main_window)
    except Exception as e:
        print(f"[WARN] MuseTalk reload failed: {e}")


def refresh_musetalk_audio_for_media(main_window: "MainWindow") -> None:
    """Re-derive lip-sync audio after new media loads. No-op when lip-sync is off."""
    try:
        if not bool(main_window.control.get("MuseTalkEnableToggle", False)):
            return
        _prepare_musetalk_audio(main_window)
    except Exception as e:
        print(f"[WARN] MuseTalk media refresh failed: {e}")


def _fps_from_media_file(media_path) -> float:
    """Read the container's frame rate straight from the file.

    Opening the media directly makes fps detection independent of playback
    state: at toggle time ``media_capture`` may be closed and
    ``recording_source_fps`` is still 0 because ``process_video`` has not run,
    so both would fall through to the 25.0 default.
    """
    if not media_path:
        return 0.0
    cap = None
    try:
        cap = cv2.VideoCapture(str(media_path))
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps > 1e-3:
                return fps
    except Exception:
        pass
    finally:
        if cap is not None:
            cap.release()
    return 0.0


def _musetalk_source_fps(vp) -> float:
    """Frame rate that maps frame indices to audio time.

    The media's own rate, not ``vp.fps``: that one holds the playback/recording
    target, which a user FPS cap can push away from the source rate. Sources are
    tried most-authoritative first and the chosen one is logged so a wrong audio
    alignment is diagnosable instead of silent.
    """
    # recording_source_fps is the source rate captured by process_video; the live
    # media_capture is next; a direct file read covers the pre-playback toggle.
    src_fps = 0.0
    try:
        src_fps = float(getattr(vp, "recording_source_fps", 0) or 0.0)
    except (TypeError, ValueError):
        src_fps = 0.0
    if src_fps > 1e-3:
        print(f"[INFO] MuseTalk: source fps {src_fps:.3f} (recording_source_fps)")
        return src_fps

    capture = getattr(vp, "media_capture", None)
    if capture is not None:
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps > 1e-3:
                print(f"[INFO] MuseTalk: source fps {fps:.3f} (media_capture)")
                return fps
        except Exception:
            pass

    media_path = getattr(vp, "media_path", None)
    fps = _fps_from_media_file(media_path)
    if fps > 1e-3:
        print(f"[INFO] MuseTalk: source fps {fps:.3f} (container file)")
        return fps

    try:
        fps = float(getattr(vp, "fps", 0) or 0.0)
    except (TypeError, ValueError):
        fps = 0.0
    if fps > 1e-3:
        print(f"[INFO] MuseTalk: source fps {fps:.3f} (playback target, capped?)")
        return fps

    print("[WARN] MuseTalk: could not detect source fps; assuming 25.0")
    return 25.0


def _prepare_musetalk_audio(
    main_window: "MainWindow",
    *,
    source: str | None = None,
    audio_path: str | None = None,
) -> None:
    mp = main_window.models_processor
    engine = getattr(mp, "musetalk_engine", None)
    if engine is None or not engine.is_loaded:
        if not mp.ensure_musetalk_loaded():
            return
        engine = mp.musetalk_engine
    if engine is None:
        return

    vp = getattr(main_window, "video_processor", None)
    fps = 25.0 if vp is None else _musetalk_source_fps(vp)

    if source is None:
        source = str(
            main_window.control.get("MuseTalkAudioSourceSelection", "Video track")
        )
    if source == "External file":
        if audio_path is None:
            audio_path = main_window.control.get("MuseTalkAudioPathText", "")
        audio_path = str(audio_path or "").strip()
        if not audio_path:
            print("[WARN] MuseTalk: set External audio path.")
            return
        engine.prepare_audio(audio_path, fps, is_video_container=False)
        return

    media_path = getattr(vp, "media_path", None) if vp is not None else None
    if not media_path:
        print("[WARN] MuseTalk: load a video first (Video track audio).")
        return
    engine.prepare_audio(media_path, fps, is_video_container=True)


def handle_ff_auto_quality_toggle(main_window: "MainWindow", new_value: bool) -> None:
    """Disable manual FFQualitySlider while auto source-quality matching is enabled."""
    quality_widget = main_window.parameter_widgets.get("FFQualitySlider")
    if quality_widget is None:
        return

    manual_enabled = not bool(new_value)
    quality_widget.setEnabled(manual_enabled)
    if hasattr(quality_widget, "row_widget") and quality_widget.row_widget:
        quality_widget.row_widget.setEnabled(manual_enabled)
    if hasattr(quality_widget, "label_widget") and quality_widget.label_widget:
        quality_widget.label_widget.setEnabled(manual_enabled)
    if (
        hasattr(quality_widget, "reset_default_button")
        and quality_widget.reset_default_button
    ):
        quality_widget.reset_default_button.setEnabled(manual_enabled)
    if hasattr(quality_widget, "line_edit") and quality_widget.line_edit:
        quality_widget.line_edit.setEnabled(manual_enabled)


def handle_sort_embeddings_az_toggle(
    main_window: "MainWindow", new_value: bool, *args
) -> None:
    if not new_value:
        return
    try:
        from app.ui.widgets.actions import list_view_actions

        list_view_actions.sort_embeddings_list_az(main_window)
    except Exception as e:
        print(f"[ERROR] sort embeddings: {e}")
        traceback.print_exc()


def handle_seek_bar_thumbnails_toggle(main_window: "MainWindow", enabled: bool):
    thumb = None
    composite = None

    for attr in ("compositeTimeline", "composite_timeline", "timelineWidget"):
        composite = getattr(main_window, attr, None)
        if composite is not None and hasattr(composite, "thumbnail_track"):
            thumb = composite.thumbnail_track
            break

    if thumb is None:
        slider = getattr(main_window, "videoSeekSlider", None)
        if slider is not None:
            parent = slider.parent()
            if parent is not None and hasattr(parent, "thumbnail_track"):
                composite = parent
                thumb = parent.thumbnail_track

    if thumb is None:
        return

    layout = getattr(composite, "layout", None) if composite is not None else None
    if layout is not None and not hasattr(layout, "setSpacing"):
        layout = None

    scroll_area = getattr(main_window, "timelineScrollArea", None)

    if enabled:
        if layout is not None:
            layout.setSpacing(2)
            layout.setContentsMargins(0, 0, 0, 0)
        thumb.setFixedHeight(40)
        thumb.setMaximumHeight(40)
        thumb.setVisible(True)
        if composite is not None:
            composite.setMinimumHeight(0)
            composite.setMaximumHeight(16777215)
        if scroll_area is not None:
            scroll_area.setMinimumHeight(0)
            scroll_area.setMaximumHeight(16777215)
        thumb.request_thumbnails()
    else:
        if getattr(thumb, "worker", None) and thumb.worker.isRunning():
            thumb.worker.cancel()
            thumb.worker.wait()
        thumb.thumbnail_cache.clear()
        thumb.expected_intervals.clear()
        thumb.setVisible(False)
        thumb.setFixedHeight(0)
        thumb.setMaximumHeight(0)
        if layout is not None:
            layout.setSpacing(0)
            layout.setContentsMargins(0, 0, 0, 0)
        if composite is not None:
            # Keep only the slider height (~20-28px typical)
            slider = getattr(composite, "slider", None) or getattr(
                main_window, "videoSeekSlider", None
            )
            h = slider.height() if slider is not None else 24
            composite.setFixedHeight(h)
            composite.setMaximumHeight(h)
            composite.adjustSize()
            composite.updateGeometry()
        if scroll_area is not None:
            h = composite.height() if composite is not None else 24
            scroll_area.setFixedHeight(h)
            scroll_area.setMaximumHeight(h)
            scroll_area.adjustSize()
            scroll_area.updateGeometry()
        thumb.update()


def reset_face_editor_expression_params(main_window: "MainWindow"):
    from app.ui.widgets.actions import common_actions as common_widget_actions

    defaults = {
        "EyesOpenRatioDecimalSlider": 0.00,
        "LipsOpenRatioDecimalSlider": 0.00,
        "HeadPitchSlider": 0,
        "HeadYawSlider": 0,
        "HeadRollSlider": 0,
        "XAxisMovementDecimalSlider": 0.00,
        "YAxisMovementDecimalSlider": 0.00,
        "ZAxisMovementDecimalSlider": 1.00,
        "MouthPoutingDecimalSlider": 0.00,
        "MouthPursingDecimalSlider": 0.00,
        "MouthGrinDecimalSlider": 0.00,
        "LipsCloseOpenSlider": 0,
        "MouthSmileDecimalSlider": 0.00,
        "EyeWinkDecimalSlider": 0.00,
        "EyeBrowsDirectionDecimalSlider": 0.00,
        "EyeGazeHorizontalDecimalSlider": 0.00,
        "EyeGazeVerticalDecimalSlider": 0.00,
    }

    previous_batch = getattr(main_window, "_batch_update_in_progress", False)
    main_window._batch_update_in_progress = True
    try:
        for name, value in defaults.items():
            common_widget_actions.update_parameter(
                main_window, name, value, enable_refresh_frame=False
            )
            widget = main_window.parameter_widgets.get(name)
            if widget:
                widget.enable_refresh_frame = False
                common_widget_actions._set_single_widget_value(widget, value)
                widget.enable_refresh_frame = True
    finally:
        main_window._batch_update_in_progress = previous_batch
        if not previous_batch:
            common_widget_actions.refresh_frame(main_window)


def handle_auto_load_target_folder_toggle(main_window: "MainWindow", enabled: bool):
    from app.ui.widgets.actions import list_view_actions

    enabled = bool(enabled)
    control = getattr(main_window, "control", None)
    if isinstance(control, dict):
        control["AutoLoadTargetFolderToggle"] = enabled
    if not enabled:
        recursive_widget = None
        widgets = getattr(main_window, "parameter_widgets", None)
        if isinstance(widgets, dict):
            recursive_widget = widgets.get("AutoLoadTargetFolderRecursiveToggle")
        if recursive_widget is not None and bool(recursive_widget.isChecked()):
            recursive_widget.blockSignals(True)
            recursive_widget.setChecked(False)
            recursive_widget.blockSignals(False)
        if isinstance(control, dict):
            control["AutoLoadTargetFolderRecursiveToggle"] = False

    # Restore path into the line edit if only last_target_media_folder_path is set
    if enabled:
        line = getattr(main_window, "targetVideosPathLineEdit", None)
        current = (
            (line.text() or "").strip()
            if line is not None and hasattr(line, "text")
            else ""
        )
        last = (getattr(main_window, "last_target_media_folder_path", "") or "").strip()
        if not current and last and os.path.isdir(last):
            list_view_actions.set_target_media_path_display(main_window, last)

    list_view_actions.set_target_folder_auto_watch(main_window, enabled)


def handle_auto_load_target_folder_recursive_toggle(
    main_window: "MainWindow", enabled: bool
):
    from app.ui.widgets.actions import list_view_actions

    control = getattr(main_window, "control", None)
    if not isinstance(control, dict):
        return
    control["AutoLoadTargetFolderRecursiveToggle"] = bool(enabled)
    auto_enabled = bool(control.get("AutoLoadTargetFolderToggle", False))
    if not auto_enabled:
        control["AutoLoadTargetFolderRecursiveToggle"] = False
    list_view_actions.set_target_folder_auto_watch(main_window, auto_enabled)


def _pipeline_upscaler_last_error(main_window: "MainWindow") -> str:
    engine = getattr(main_window.models_processor, "pipeline_upscaler_engine", None)
    detail = getattr(engine, "_last_error", None) if engine is not None else None
    if detail:
        return str(detail)
    return (
        "Pipeline upscaler could not load. Check the console for missing "
        "Python packages or Hugging Face download errors."
    )


def _warn_pipeline_upscaler_load_failed(
    main_window: "MainWindow", *, title: str = "Pipeline Upscaler"
) -> None:
    message = _pipeline_upscaler_last_error(main_window)
    print(f"[WARN] {message}")
    try:
        if isinstance(main_window, QtWidgets.QWidget):
            QtWidgets.QMessageBox.warning(main_window, title, message)
    except Exception:
        pass


def handle_pipeline_upscaler_toggle_change(
    main_window: "MainWindow", new_value: Any = None, *_, **__
) -> None:
    """Load/unload the last-stage upscaler when the pipeline toggle changes."""
    try:
        enabled = (
            bool(main_window.control.get("PipelineUpscalerEnableToggle", False))
            if new_value is None
            else bool(new_value)
        )
        mp = main_window.models_processor
        if enabled:
            from app.processors.pytorch_extras.pipeline_upscaler.scale import (
                pipeline_upscaler_type,
            )

            kind = pipeline_upscaler_type(main_window.control)
            # update_control runs this *before* storing the new type when the
            # combo changes; the toggle path still reads the stored type.
            try:
                n_threads = int(main_window.control.get("nThreadsSlider", 1) or 1)
            except (TypeError, ValueError):
                n_threads = 1
            if n_threads > 1:
                print(
                    "[WARN] Pipeline upscaler: set Number of Threads to 1 for "
                    "stable temporal behaviour (workers otherwise finish out of order)."
                )
            if not mp.ensure_pipeline_upscaler_loaded(kind):
                _warn_pipeline_upscaler_load_failed(main_window)
                return
        else:
            mp.unload_pipeline_upscaler()
    except Exception as e:
        print(f"[WARN] Pipeline upscaler toggle handler failed: {e}")


def handle_pipeline_upscaler_type_change(
    main_window: "MainWindow", new_value: Any = None, *_, **__
) -> None:
    """Reload weights when the last-stage upscaler model selection changes."""
    try:
        enabled = bool(main_window.control.get("PipelineUpscalerEnableToggle", False))
        if not enabled:
            return
        kind = (
            str(new_value)
            if new_value is not None
            else str(
                main_window.control.get("PipelineUpscalerTypeSelection", "HYPIR SD2")
            )
        )
        mp = main_window.models_processor
        mp.unload_pipeline_upscaler()
        if not mp.ensure_pipeline_upscaler_loaded(kind):
            _warn_pipeline_upscaler_load_failed(main_window)
    except Exception as e:
        print(f"[WARN] Pipeline upscaler type handler failed: {e}")


def reload_pipeline_upscaler_if_enabled(main_window: "MainWindow") -> None:
    """Reload last-stage upscaler after a VRAM flush. No-op when the toggle is off."""
    try:
        if not bool(main_window.control.get("PipelineUpscalerEnableToggle", False)):
            return
        print("[INFO] Pipeline upscaler: reloading after VRAM flush...")
        if not main_window.models_processor.ensure_pipeline_upscaler_loaded():
            print(
                "[WARN] Pipeline upscaler could not be reloaded. "
                f"{_pipeline_upscaler_last_error(main_window)}"
            )
    except Exception as e:
        print(f"[WARN] Pipeline upscaler reload failed: {e}")

