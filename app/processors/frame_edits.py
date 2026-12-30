from typing import TYPE_CHECKING, Any
import logging
import os

import torch
import numpy as np
from torchvision.transforms import v2

from app.processors.step_times import timed
from app.processors.utils import faceutil
from app.processors.face_editors import (
    expression_lp_stitch_profile_scope,
    slice_lp_motion_batch,
)

if TYPE_CHECKING:
    from app.processors.models_processor import ModelsProcessor

_logger = logging.getLogger(__name__)


def _lp_motion_batch2_disabled() -> bool:
    return os.environ.get("VISIOMASTER_LP_MOTION_NO_BATCH2", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _recast_driver_ref_enabled(parameters: dict | None = None) -> bool:
    """VISIOMASTER_RECAST_DRIVER_REF=0 forces legacy absolute driver expression."""
    if os.environ.get("VISIOMASTER_RECAST_DRIVER_REF", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    if parameters is not None:
        return bool(parameters.get("RecastDriverNeutralRefToggle", True))
    return True


def _env_truthy_local(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _face_expression_has_active_work(parameters: dict, mode: str) -> bool:
    """
    False when the restorer would accumulate zero motion (e.g. Simple with neither eyes nor lips).
    Avoids motion/appearance/warp cost for no-op configs.
    """
    if mode == "Simple":
        animation_region = (
            parameters.get("FaceExpressionAnimationRegionSelection", "all") or "all"
        )
        if not isinstance(animation_region, str):
            return True
        return (
            "all" in animation_region
            or "eyes" in animation_region
            or "lips" in animation_region
        )
    perf = parameters.get(
        "FaceExpressionAdvancedPerformanceEyesLipsOnlyToggle", False
    )
    if parameters.get("FaceExpressionEyesToggle", False):
        return True
    if parameters.get("FaceExpressionLipsToggle", False):
        return True
    if not perf and parameters.get("FaceExpressionBrowsToggle", False):
        return True
    if not perf and parameters.get("FaceExpressionGeneralToggle", False):
        return True
    return False


def _lock_gaze_to_camera(
    motion: torch.Tensor,
    target_info: dict,
    rotation: torch.Tensor,
    eyes_open_ratio: float,
    strength: float,
    vertical_offset: float,
) -> torch.Tensor:
    """
    Turn the eyes of ``motion`` (offsets from the target keypoints) to the camera.

    It works on the finished motion, so only ``strength`` decides how far the eyes
    turn, whatever the other eye settings are. It fades out on closing eyes, to keep
    blinks, and on faces seen from the side. Constants from upstream's gaze lock.
    """
    openness_gate = max(0.0, min(1.0, (eyes_open_ratio - 0.15) / 0.07))
    if strength * openness_gate <= 0.0:
        return motion

    # Everything stays in tensors: reading a value back would wait for the GPU.
    yaw = torch.deg2rad(target_info["yaw"].reshape(()).clamp(-90.0, 90.0))
    pitch = target_info["pitch"].reshape(())
    weight = (strength * openness_gate * 1.25 * torch.cos(yaw) ** 2).clamp(0.0, 1.0)

    # Where the camera axis falls for this head pose, as an eye expression offset.
    camera = rotation[0, 2]
    gaze_x = camera[0] * 0.035
    gaze_y = camera[1] * 0.020 - pitch * 0.0003 + vertical_offset * 0.015
    gaze = torch.stack(
        [
            0.040 * torch.tanh(gaze_x / 0.040),
            0.020 * torch.tanh(gaze_y / 0.020),
        ]
    )

    eyes, lids = [11, 15], [13, 16]
    scale = target_info["scale"].reshape(())
    current = motion[:, eyes, :2]
    wanted = scale * (gaze - target_info["exp"][:, eyes, :2])
    shift = (wanted - current) * weight

    motion = motion.clone()
    motion[:, eyes, :2] = current + shift
    # The lids follow part of the vertical turn, or the white of the eye shows.
    motion[:, lids, 1] += shift[..., 1] * 0.35
    return motion


def _merge_lip_motion_candidates(
    relative_lip_motion: torch.Tensor,
    absolute_retarget_lip_motion: torch.Tensor,
    lip_indices: list[int],
    blend_factor: float = 0.50,
) -> torch.Tensor:
    """
    Structural decoupling merge for Advanced lips:
    relative branch keeps shape (smirk, width, pout) on X;
    absolute retargeting keeps jaw drop and mouth opening on Y/Z.
    """
    merged_lip_motion = relative_lip_motion.clone()
    for idx in lip_indices:
        merged_lip_motion[:, idx, 1] = torch.lerp(
            relative_lip_motion[:, idx, 1],
            absolute_retarget_lip_motion[:, idx, 1],
            blend_factor,
        )
        merged_lip_motion[:, idx, 2] = absolute_retarget_lip_motion[:, idx, 2]
    return merged_lip_motion


class FrameEdits:
    """
    Manages Face Editing operations (Expression restoration, LivePortrait editing, Makeup).
    Moves high-level processing logic out of FrameWorker.

    This class handles the 'LivePortrait' pipeline, including:
    - Motion Extraction (Pose, Expression)
    - Temporal Smoothing (SmartSmoother & OneEuroFilter)
    - Feature Retargeting (Eyes, Lips)
    - Image Warping and Pasting
    """

    def __init__(self, models_processor: "ModelsProcessor"):
        """
        Initializes the FrameEdits class.

        Args:
            models_processor: Reference to the central model manager (provides models & device).
        """
        self.models_processor = models_processor

        # Transforms will be updated per frame/settings via set_transforms
        self.t256_face: v2.Resize = v2.Resize(
            (256, 256),
            interpolation=v2.InterpolationMode.BILINEAR,
        )
        self.interpolation_expression_faceeditor_back = None

        # Per-face EMA state for the optional Recast expression smoothing
        # (``RecastExpressionSmoothToggle``). Keyed by a quantized face centroid
        # so multiple faces in a frame are smoothed independently.
        self._recast_exp_state: dict = {}
        # Per-face neutral driver expression reference for Enhancement mode
        # (first-frame exp_d from motion). Same centroid matching as EMA.
        self._recast_driver_exp_ref: dict = {}

        # Cache for Face Shaping GPU to prevent recreating meshgrids
        self._shaping_cache: dict[str, Any] | None = None

    def set_transforms(self, t256_face, interpolation_expression_faceeditor_back):
        """
        Updates the scaling transforms and interpolation modes based on current control settings.
        Called from FrameWorker.set_scaling_transforms.

        Always sets self.t256_face so callers never fall back to a lazy init that
        ignores the requested interpolation mode.
        """
        if t256_face is not None:
            self.t256_face = t256_face
        else:
            self.t256_face = v2.Resize(
                (256, 256),
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=False,
            )
        self.interpolation_expression_faceeditor_back = (
            interpolation_expression_faceeditor_back
        )

    def _apply_kornia_warp(
        self, out: torch.Tensor, M_c2o: np.ndarray, dsize: tuple
    ) -> torch.Tensor:
        """
        Internal helper to warp and paste the processed face back into the original frame using Kornia.
        Optimized to reduce code duplication and improve PCIe transfer latency.

        Args:
            out: The processed face tensor (C, H, W).
            M_c2o: Transformation matrix (Crop to Original).
            dsize: Destination size (Height, Width) of the full frame.

        Returns:
            torch.Tensor: The warped tensor ready for blending.
        """
        out = faceutil.pad_image_by_size(out, dsize)

        return faceutil.warp_affine_np(out, M_c2o, (dsize[0], dsize[1])).squeeze(0)

    @staticmethod
    def _bias_target_eye_ratio(eye_ratio: torch.Tensor, bias: float) -> torch.Tensor:
        """Shift the target openness of a [source_l, source_r, target] ratio tensor."""
        biased = eye_ratio.clone()
        biased[:, -1] = torch.clamp(biased[:, -1] + bias, min=0.0)
        return biased

    @timed("Expression Restorer")
    def apply_face_expression_restorer(
        self,
        driving: torch.Tensor,
        target: torch.Tensor,
        parameters: dict,
        driving_kps: np.ndarray = None,
        control: dict | None = None,
    ) -> torch.Tensor:
        """
        Restores the expression of the face using the LivePortrait model pipeline.

        Features:
        - Target Smoothing to reduce global jitter.
        - Ratio Smoothing (Eyes/Lips) to reduce high-frequency jitter on cilia/mouth.
        - Smart Dynamic Boost for Micro-Expressions: Amplifies subtle motions while
          protecting strong expressions from distortion.

        Args:
            driving: The original face tensor (source of expression).
            target: The swapped face tensor (destination of expression).
            parameters: Dictionary containing UI parameters.

        Returns:
            torch.Tensor: The expression-restored face image.
        """
        # SETUP THE ASYNCHRONOUS CONTEXT
        import contextlib

        # VRAM Leak: Creating a new cuda.Stream() per frame fragments the Caching Allocator
        # and explodes VRAM. We use the current stream (inherited from FrameWorker) instead.
        local_stream = (
            torch.cuda.current_stream() if torch.cuda.is_available() else None
        )
        stream_context = (
            torch.cuda.stream(local_stream)
            if local_stream
            else contextlib.nullcontext()
        )

        with stream_context:
            with expression_lp_stitch_profile_scope(self.models_processor):
                # --- CONFIGURATION ---
                # A global setting: it lives in control, never in the face parameters.
                use_mean_eyes = (control or {}).get("LandmarkMeanEyesToggle", False)
                # Sanitized Mode Selection
                mode_raw = parameters.get("FaceExpressionModeSelection", "Advanced")
                mode = mode_raw.strip() if isinstance(mode_raw, str) else "Advanced"
    
                # PARAMETER: Micro-Expression Strength
                # 1.0 = Realistic Transfer. < 1.0 = Dampened. > 1.0 = Boosted.
                micro_expression_boost = parameters.get(
                    "FaceExpressionMicroExpressionBoostDecimalSlider", 0.50
                )

                if not _face_expression_has_active_work(parameters, mode):
                    return target
    
                # --- DRIVING FACE PROCESSING ---
                if driving_kps is not None and not np.all(driving_kps == 0):
                    driving_lmk_crop = driving_kps
                else:
                    _, driving_lmk_crop, _ = self.models_processor.run_detect_landmark(
                        driving,
                        bbox=np.array([0, 0, 512, 512]),
                        det_kpss=[],
                        detect_mode="203",
                        score=0.5,
                        from_points=False,
                        use_mean_eyes=use_mean_eyes,
                    )
                    _logger.debug(
                        "Could not get kps_203, running separate detection on driving face."
                    )
    
                if driving_lmk_crop is None or (
                    hasattr(driving_lmk_crop, "__len__") and len(driving_lmk_crop) == 0
                ):
                    return target
    
                interp_mode = (
                    self.interpolation_expression_faceeditor_back
                    if self.interpolation_expression_faceeditor_back is not None
                    else v2.InterpolationMode.BILINEAR
                )
    
                # Warp driving face
                driving_face_512, _, _ = faceutil.warp_face_by_face_landmark_x(
                    driving,
                    driving_lmk_crop,
                    dsize=512,
                    scale=parameters.get("FaceExpressionCropScaleBothDecimalSlider", 2.3),
                    vy_ratio=parameters.get(
                        "FaceExpressionVYRatioBothDecimalSlider", -0.125
                    ),
                    interpolation=interp_mode,
                )
    
                driving_face_256 = self.t256_face(driving_face_512)
    
                # Calculate Raw Ratios (Eyes/Lips openness)
                c_d_eyes_lst = faceutil.calc_eye_close_ratio(driving_lmk_crop[None])
                c_d_lip_lst = faceutil.calc_lip_close_ratio(driving_lmk_crop[None])
    
                # --- TARGET FACE ---
                target = target.clamp(0, 255).type(torch.uint8)

                # Always run detection on the target face to get landmarks for warping
                _, source_lmk, _ = self.models_processor.run_detect_landmark(
                    target,
                    bbox=np.array([0, 0, 512, 512], dtype=np.float32),
                    det_kpss=None,
                    detect_mode="203",
                    score=0.5,
                    from_points=False,
                    use_mean_eyes=use_mean_eyes,
                )

                if source_lmk is None or (
                    hasattr(source_lmk, "__len__") and len(source_lmk) == 0
                ):
                    return target.type(torch.float32)
    
                target_face_512, M_o2c, M_c2o = faceutil.warp_face_by_face_landmark_x(
                    target,
                    source_lmk,
                    dsize=512,
                    scale=parameters.get("FaceExpressionCropScaleBothDecimalSlider", 2.3),
                    vy_ratio=parameters.get(
                        "FaceExpressionVYRatioBothDecimalSlider", -0.125
                    ),
                    interpolation=interp_mode,
                )
                target_face_256 = self.t256_face(target_face_512)

                # Motion: one batched run (driving + target) when ORT/TRT accepts batch 2.
                if not _lp_motion_batch2_disabled():
                    try:
                        motion_b = self.models_processor.lp_motion_extractor(
                            torch.stack(
                                [driving_face_256.float(), target_face_256.float()],
                                dim=0,
                            ),
                            "Human-Face",
                        )
                        x_d_i_info = slice_lp_motion_batch(motion_b, 0)
                        x_s_info = slice_lp_motion_batch(motion_b, 1)
                    except Exception:
                        _logger.debug(
                            "LivePortrait motion batch-2 failed; using two sequential runs.",
                            exc_info=True,
                        )
                        x_d_i_info = self.models_processor.lp_motion_extractor(
                            driving_face_256, "Human-Face"
                        )
                        x_s_info = self.models_processor.lp_motion_extractor(
                            target_face_256, "Human-Face"
                        )
                else:
                    x_d_i_info = self.models_processor.lp_motion_extractor(
                        driving_face_256, "Human-Face"
                    )
                    x_s_info = self.models_processor.lp_motion_extractor(
                        target_face_256, "Human-Face"
                    )
    
                # Prepare Target Features
                x_c_s = x_s_info["kp"]
                R_s = faceutil.get_rotation_matrix(
                    x_s_info["pitch"], x_s_info["yaw"], x_s_info["roll"]
                )
                x_s = faceutil.transform_keypoint(x_s_info)
    
                face_editor_type = parameters.get("FaceEditorTypeSelection", "Human-Face")
    
                # --- ZERO-TRANSLATION PRE-CALCULATION ---
                default_delta_raw = self.models_processor.lp_stitch(
                    x_s, x_s, face_editor_type
                )
                default_delta_exp = default_delta_raw[..., :-2].reshape(x_s.shape[0], 21, 3)
    
                # --- INDICES DEFINITION ---
                brow_indices = [1, 2]  # Eyebrows (elevation, frowning)
                eye_indices = [11, 13, 15, 16, 18]  # Eyes (blinking, gaze direction)
                lip_indices = [3, 6, 12, 14, 17, 19, 20]  # Mouth (lips, smiling, opening)
    
                # --- Granular breakdown of "General" structural indices ---
                nose_indices = [5]  # Nose tip and bridge
                jaw_indices = [7]  # Lower jaw / chin (critical for talking)
                cheek_indices = [0, 4]  # Lower cheeks (squish when smiling)
                contour_indices = [8, 9]  # Side face contours / Jawline
                head_top_indices = [10]  # Upper forehead / head stability
    
                # Recombining them into a customizable General list.
                general_indices = []
                if parameters.get("FaceExpressionGeneralNoseToggle", True):
                    general_indices.extend(nose_indices)
                if parameters.get("FaceExpressionGeneralJawToggle", True):
                    general_indices.extend(jaw_indices)
                if parameters.get("FaceExpressionGeneralCheekToggle", True):
                    general_indices.extend(cheek_indices)
                if parameters.get("FaceExpressionGeneralContourToggle", True):
                    general_indices.extend(contour_indices)
                if parameters.get("FaceExpressionGeneralHeadToggle", True):
                    general_indices.extend(head_top_indices)
    
                # Anchor
                R_anchor = R_s
                t_anchor = x_s_info["t"].clone()
                t_anchor[..., 2].fill_(0)
                scale_anchor = x_s_info["scale"]
    
                # Load Lip Array (Neutral reference for lips)
                lp_lip_array = torch.from_numpy(self.models_processor.lp_lip_array).to(
                    dtype=torch.float32, device=self.models_processor.device
                )
    
                # --- SHARED HELPER FUNCTION ---
                def get_component_motion(
                    indices,
                    driving_exp,
                    multiplier,
                    extra_delta=0,
                    is_relative=False,
                    neutral_ref=None,
                    use_boost=False,
                    neutral_factor: float = 0.3,
                ):
                    """
                    Helper to calculate motion with 'Smart Dynamic Boost' and 'Neutral Factor'.
                    """
                    delta_local = x_s_info["exp"].clone()

                    # If we dampen the expression towards neutral, the retargeting offsets
                    # (extra_delta) must be dampened by the same ratio to prevent decoupled
                    # floating features.
                    if isinstance(extra_delta, torch.Tensor) or extra_delta != 0:
                        extra_delta = extra_delta * neutral_factor

                    if is_relative:
                        # Relative Motion Calculation
                        ref = neutral_ref if neutral_ref is not None else 0
                        if isinstance(ref, torch.Tensor) and ref.shape[-2] == 21:
                            ref_part = ref[..., indices, :]
                        else:
                            ref_part = ref
    
                        # Calculate the raw difference (motion intent)
                        raw_diff = driving_exp[:, indices, :] - ref_part
    
                        # --- SMART DYNAMIC BOOST ---
                        boost_val = micro_expression_boost if use_boost else 1.0
    
                        if use_boost and boost_val > 1.0:
                            magnitude = torch.abs(raw_diff)
                            decay = torch.exp(-10.0 * magnitude)
                            dynamic_scale = 1.0 + (boost_val - 1.0) * decay
                            diff = raw_diff * dynamic_scale
                        else:
                            diff = raw_diff * boost_val
    
                        # --- NEUTRAL FACTOR (Anti-Surenchère) ---
                        diff = diff * neutral_factor
    
                        delta_local[:, indices, :] = x_s_info["exp"][:, indices, :] + diff
                    else:
                        # Absolute Motion
                        target_exp = driving_exp[:, indices, :]
                        current_exp = x_s_info["exp"][:, indices, :]
    
                        delta_local[:, indices, :] = (
                            current_exp * (1 - neutral_factor) + target_exp * neutral_factor
                        )
    
                    # Projection & Refinement
                    x_proj = scale_anchor * (x_c_s @ R_anchor + delta_local) + t_anchor
                    raw_delta = self.models_processor.lp_stitch(
                        x_s, x_proj, face_editor_type
                    )
                    refinement_exp = raw_delta[..., :-2].reshape(x_s.shape[0], 21, 3)
    
                    x_target = x_proj + (refinement_exp - default_delta_exp) + extra_delta
                    return (x_target - x_s) * multiplier
    
                def merge_eye_motion_candidates(
                    relative_motion, absolute_motion, normalize_eyes_enabled=False
                ):
                    """
                    Relative Lids + Retargeted Gaze eye merge:
                    - keep horizontal gaze direction from the absolute + retargeted eye motion
                    - keep eyelid/blink shape from the relative eye motion
                    - blend back some retargeted vertical lid motion so Normalize Eyes
                      and Eyes Multiplier still have visible influence
                    """
                    merged_motion = relative_motion.clone()
    
                    # Landmark 11/15 X is the clearest eyeball-direction signal.
                    # Keep it fully from the absolute + retargeted branch for better gaze stability.
                    merged_motion[:, 11, 0] = absolute_motion[:, 11, 0]
                    merged_motion[:, 15, 0] = absolute_motion[:, 15, 0]
    
                    # Vertical eye motion carries both lid state and some gaze drift.
                    # Blend a limited amount of the retargeted branch back in so the
                    # shipped mode still benefits from Normalize Eyes / Eyes Multiplier
                    # without losing the relative eyelid feel that made it useful.
                    eyelid_blend = 0.45 if normalize_eyes_enabled else 0.30
                    eye_center_blend = 0.35 if normalize_eyes_enabled else 0.20
    
                    for idx in (11, 15):
                        merged_motion[:, idx, 1] = torch.lerp(
                            relative_motion[:, idx, 1],
                            absolute_motion[:, idx, 1],
                            eye_center_blend,
                        )
    
                    for idx in (13, 16):
                        merged_motion[:, idx, 1] = torch.lerp(
                            relative_motion[:, idx, 1],
                            absolute_motion[:, idx, 1],
                            eyelid_blend,
                        )
    
                    return merged_motion
    
                accumulated_motion = torch.zeros_like(x_s)
    
                # --- MODE PROCESSING ---
                if mode == "Simple":
                    # SIMPLE MODE
                    driving_multiplier = parameters.get(
                        "FaceExpressionFriendlyFactorDecimalSlider", 1.0
                    )
                    neutral_factor = parameters.get(
                        "FaceExpressionNeutralDecimalSlider", 1.0
                    )

                    animation_region = parameters.get(
                        "FaceExpressionAnimationRegionSelection", "all"
                    )
                    if not animation_region:
                        animation_region = "all"
    
                    has_eyes = "eyes" in animation_region or "all" in animation_region
                    has_lips = "lips" in animation_region or "all" in animation_region
    
                    # Lip Normalization Logic (Optional)
                    flag_normalize_lip = parameters.get(
                        "FaceExpressionNormalizeLipsEnableToggle", True
                    )
                    lip_normalize_threshold = parameters.get(
                        "FaceExpressionNormalizeLipsThresholdDecimalSlider", 0.03
                    )
                    lips_retarget_delta = 0
                    if flag_normalize_lip and source_lmk is not None:
                        combined_lip_ratio = faceutil.calc_combined_lip_ratio(
                            c_d_lip_lst, source_lmk, device=self.models_processor.device
                        )
                        if combined_lip_ratio[0][0] >= lip_normalize_threshold:
                            lips_retarget_delta = self.models_processor.lp_retarget_lip(
                                x_s, combined_lip_ratio
                            )
    
                    if has_eyes:
                        accumulated_motion += get_component_motion(
                            eye_indices,
                            x_d_i_info["exp"],
                            driving_multiplier,
                            is_relative=True,
                            use_boost=False,
                            neutral_factor=neutral_factor,
                        )

                    if has_lips:
                        accumulated_motion += get_component_motion(
                            lip_indices,
                            x_d_i_info["exp"],
                            driving_multiplier,
                            extra_delta=lips_retarget_delta,
                            is_relative=True,
                            neutral_ref=lp_lip_array,
                            use_boost=False,
                            neutral_factor=neutral_factor,
                        )
    
                else:
                    # ADVANCED MODE
                    driving_multiplier_eyes = parameters.get(
                        "FaceExpressionFriendlyFactorEyesDecimalSlider", 1.0
                    )
                    driving_multiplier_lips = parameters.get(
                        "FaceExpressionFriendlyFactorLipsDecimalSlider", 1.0
                    )
                    driving_multiplier_brows = parameters.get(
                        "FaceExpressionFriendlyFactorBrowsDecimalSlider", 1.0
                    )
                    driving_multiplier_general = parameters.get(
                        "FaceExpressionFriendlyFactorGeneralDecimalSlider", 1.0
                    )
    
                    flag_activate_eyes = parameters.get("FaceExpressionEyesToggle", False)
                    flag_activate_lips = parameters.get("FaceExpressionLipsToggle", False)
                    flag_activate_brows = parameters.get("FaceExpressionBrowsToggle", False)
                    flag_activate_general = parameters.get(
                        "FaceExpressionGeneralToggle", False
                    )

                    if parameters.get(
                        "FaceExpressionAdvancedPerformanceEyesLipsOnlyToggle", False
                    ):
                        flag_activate_brows = False
                        flag_activate_general = False
    
                    flag_relative_eyes = parameters.get(
                        "FaceExpressionRelativeEyesToggle", False
                    )
                    flag_retarget_eyes = parameters.get(
                        "FaceExpressionRetargetingEyesBothEnableToggle", False
                    )
                    flag_stable_gaze_eyes = parameters.get(
                        "FaceExpressionStableGazeEyesToggle", False
                    )
                    flag_relative_lips = parameters.get(
                        "FaceExpressionRelativeLipsToggle", False
                    )
                    flag_relative_brows = parameters.get(
                        "FaceExpressionRelativeBrowsToggle", False
                    )
                    flag_relative_general = parameters.get(
                        "FaceExpressionRelativeGeneralToggle", False
                    )
    
                    flag_normalize_eyes = parameters.get(
                        "FaceExpressionNormalizeEyesBothEnableToggle", True
                    )
                    eyes_normalize_threshold = parameters.get(
                        "FaceExpressionNormalizeEyesThresholdBothDecimalSlider", 0.40
                    )
                    eyes_normalize_max = parameters.get(
                        "FaceExpressionNormalizeEyesMaxBothDecimalSlider", 0.50
                    )
                    neutral_factor_eyes = parameters.get(
                        "FaceExpressionNeutral_EyesDecimalSlider", 0.3
                    )
                    neutral_factor_lips = parameters.get(
                        "FaceExpressionNeutral_LipsDecimalSlider", 0.3
                    )
                    neutral_factor_brows = parameters.get(
                        "FaceExpressionNeutral_BrowsDecimalSlider", 0.3
                    )
                    neutral_factor_general = parameters.get(
                        "FaceExpressionNeutral_GeneralDecimalSlider", 0.3
                    )
                    combined_eyes_ratio_normalize = None

                    if flag_normalize_eyes and source_lmk is not None:
                        c_d_eyes_normalize = c_d_eyes_lst
                        eyes_ratio = np.array([c_d_eyes_normalize[0][0]], dtype=np.float32)
                        eyes_ratio_normalize = max(eyes_ratio, 0.10)
                        eyes_ratio_l = min(c_d_eyes_normalize[0][0], eyes_normalize_max)
                        eyes_ratio_r = min(c_d_eyes_normalize[0][1], eyes_normalize_max)
                        eyes_ratio_max = np.array(
                            [[eyes_ratio_l, eyes_ratio_r]], dtype=np.float32
                        )
    
                        if eyes_ratio_normalize > eyes_normalize_threshold:
                            combined_eyes_ratio_normalize = (
                                faceutil.calc_combined_eye_ratio_norm(
                                    eyes_ratio_max,
                                    source_lmk,
                                    device=self.models_processor.device,
                                )
                            )
                        else:
                            combined_eyes_ratio_normalize = (
                                faceutil.calc_combined_eye_ratio(
                                    eyes_ratio_max,
                                    source_lmk,
                                    device=self.models_processor.device,
                                )
                            )
    
                    if flag_activate_eyes:
                        eyes_retarget_delta = 0
                        if flag_retarget_eyes:
                            eye_mult = parameters.get(
                                "FaceExpressionRetargetingEyesMultiplierBothDecimalSlider",
                                1.0,
                            )
                            eye_bias = float(
                                parameters.get(
                                    "FaceExpressionRetargetingEyesBiasBothDecimalSlider",
                                    0.0,
                                )
                            )
    
                            if (
                                flag_normalize_eyes
                                and combined_eyes_ratio_normalize is not None
                            ):
                                target_eye_ratio = combined_eyes_ratio_normalize
                            else:
                                target_eye_ratio = faceutil.calc_combined_eye_ratio(
                                    c_d_eyes_lst,
                                    source_lmk,
                                    device=self.models_processor.device,
                                )
    
                            eye_ratio_input = target_eye_ratio * eye_mult
                            if eye_bias != 0.0:
                                eye_ratio_input = self._bias_target_eye_ratio(
                                    eye_ratio_input, eye_bias
                                )
                            eyes_retarget_delta = self.models_processor.lp_retarget_eye(
                                x_s, eye_ratio_input, face_editor_type
                            )
    
                        if (
                            flag_stable_gaze_eyes
                            and flag_relative_eyes
                            and flag_retarget_eyes
                        ):
                            relative_eye_motion = get_component_motion(
                                eye_indices,
                                x_d_i_info["exp"],
                                1.0,
                                is_relative=True,
                                neutral_ref=0,
                                use_boost=True,
                                neutral_factor=neutral_factor_eyes,
                            )
                            absolute_retarget_eye_motion = get_component_motion(
                                eye_indices,
                                x_d_i_info["exp"],
                                1.0,
                                extra_delta=eyes_retarget_delta,
                                is_relative=False,
                                neutral_ref=0,
                                use_boost=True,
                                neutral_factor=neutral_factor_eyes,
                            )
                            accumulated_motion += (
                                merge_eye_motion_candidates(
                                    relative_eye_motion,
                                    absolute_retarget_eye_motion,
                                    normalize_eyes_enabled=flag_normalize_eyes,
                                )
                                * driving_multiplier_eyes
                            )
                        else:
                            accumulated_motion += get_component_motion(
                                eye_indices,
                                x_d_i_info["exp"],
                                driving_multiplier_eyes,
                                extra_delta=eyes_retarget_delta,
                                is_relative=flag_relative_eyes,
                                neutral_ref=0,
                                use_boost=True,
                                neutral_factor=neutral_factor_eyes,
                            )

                    if flag_activate_lips:
                        lips_retarget_delta = 0
                        lips_normalize_delta = 0
                        flag_retarget_lips = parameters.get(
                            "FaceExpressionRetargetingLipsBothEnableToggle", False
                        )

                        if flag_retarget_lips:
                            lip_mult = parameters.get(
                                "FaceExpressionRetargetingLipsMultiplierBothDecimalSlider",
                                1.0,
                            )
                            c_d_lip = faceutil.calc_combined_lip_ratio(
                                c_d_lip_lst, source_lmk, device=self.models_processor.device
                            )
                            lips_retarget_delta = self.models_processor.lp_retarget_lip(
                                x_s, c_d_lip * lip_mult, face_editor_type
                            )

                        # Relative motion is added to the mouth of the swapped face. If that
                        # mouth is already open, close it first or both openings add up.
                        # Absolute motion replaces the mouth, so it must not be closed.
                        if flag_relative_lips and parameters.get(
                            "FaceExpressionNormalizeLipsBothEnableToggle", False
                        ):
                            lip_threshold = parameters.get(
                                "FaceExpressionNormalizeLipsThresholdBothDecimalSlider",
                                0.03,
                            )
                            lip_ratio = faceutil.calc_lip_close_ratio(source_lmk[None])
                            if lip_ratio[0][0] >= lip_threshold:
                                lips_normalize_delta = (
                                    self.models_processor.lp_retarget_lip(
                                        x_s,
                                        faceutil.calc_combined_lip_ratio(
                                            [0.0],
                                            source_lmk,
                                            device=self.models_processor.device,
                                        ),
                                        face_editor_type,
                                    )
                                )

                        if flag_relative_lips and flag_retarget_lips:
                            relative_lip_motion = get_component_motion(
                                lip_indices,
                                x_d_i_info["exp"],
                                1.0,
                                extra_delta=lips_normalize_delta,
                                is_relative=True,
                                neutral_ref=lp_lip_array,
                                use_boost=True,
                                neutral_factor=neutral_factor_lips,
                            )
                            absolute_retarget_lip_motion = get_component_motion(
                                lip_indices,
                                x_d_i_info["exp"],
                                1.0,
                                extra_delta=lips_retarget_delta,
                                is_relative=False,
                                neutral_ref=lp_lip_array,
                                use_boost=True,
                                neutral_factor=neutral_factor_lips,
                            )
                            merged_lip_motion = _merge_lip_motion_candidates(
                                relative_lip_motion,
                                absolute_retarget_lip_motion,
                                lip_indices,
                            )
                            accumulated_motion += (
                                merged_lip_motion * driving_multiplier_lips
                            )
                        else:
                            accumulated_motion += get_component_motion(
                                lip_indices,
                                x_d_i_info["exp"],
                                driving_multiplier_lips,
                                extra_delta=(
                                    lips_retarget_delta
                                    if flag_retarget_lips
                                    else lips_normalize_delta
                                ),
                                is_relative=flag_relative_lips,
                                neutral_ref=lp_lip_array,
                                use_boost=True,
                                neutral_factor=neutral_factor_lips,
                            )

                    if flag_activate_brows:
                        accumulated_motion += get_component_motion(
                            brow_indices,
                            x_d_i_info["exp"],
                            driving_multiplier_brows,
                            is_relative=flag_relative_brows,
                            neutral_ref=0,
                            use_boost=True,
                            neutral_factor=neutral_factor_brows,
                        )

                    if flag_activate_general and len(general_indices) > 0:
                        accumulated_motion += get_component_motion(
                            general_indices,
                            x_d_i_info["exp"],
                            driving_multiplier_general,
                            is_relative=flag_relative_general,
                            neutral_ref=0,
                            use_boost=True,
                            neutral_factor=neutral_factor_general,
                        )
    
                    if flag_activate_eyes and parameters.get(
                        "FaceExpressionCameraGazeToggle", False
                    ):
                        accumulated_motion = _lock_gaze_to_camera(
                            accumulated_motion,
                            x_s_info,
                            R_s,
                            float(max(c_d_eyes_lst[0][0], c_d_eyes_lst[0][1])),
                            float(
                                parameters.get(
                                    "FaceExpressionCameraGazeStrengthDecimalSlider",
                                    0.50,
                                )
                            ),
                            float(
                                parameters.get(
                                    "FaceExpressionCameraGazeVerticalOffsetDecimalSlider",
                                    0.0,
                                )
                            ),
                        )

                # --- GENERATE FINAL IMAGE ---
                eps = 0.0
                raw_eps = os.environ.get("VISIOMASTER_EXPR_SKIP_WARP_EPS", "").strip()
                if raw_eps and not _env_truthy_local("VISIOMASTER_EXPR_NO_SKIP_WARP"):
                    try:
                        eps = float(raw_eps)
                    except ValueError:
                        eps = 0.0

                skip_neural_decode = (
                    eps > 0.0
                    and float(torch.max(torch.abs(accumulated_motion)).item()) <= eps
                )

                if skip_neural_decode:
                    # Saves appearance extractor + warp when motion is effectively zero.
                    out = target_face_512.float().mul_(1.0 / 255.0).clamp_(0, 1)
                    if out.dim() == 4:
                        out = out.squeeze(0)
                else:
                    x_d_i_new = x_s + accumulated_motion
                    f_s = self.models_processor.lp_appearance_feature_extractor(
                        target_face_256, "Human-Face"
                    )
                    out = self.models_processor.lp_warp_decode(
                        f_s, x_s, x_d_i_new, face_editor_type
                    )
                    out = torch.squeeze(out).clamp_(0, 1)
    
                # --- PASTE BACK ---
                dsize = (target.shape[1], target.shape[2])
                out = self._apply_kornia_warp(out, M_c2o, dsize)
                out = out.mul_(255.0).clamp_(0, 255)

        # Sync the stream safely
        if local_stream:
            local_stream.synchronize()

        return out.type(torch.float32)

    def reset_recast_driver_reference(self) -> None:
        """Drop Recast driver neutral-expression refs and EMA smoothing state."""
        self._recast_driver_exp_ref.clear()
        self._recast_exp_state.clear()

    @staticmethod
    def _recast_face_centroid(source_lmk) -> tuple[float, float]:
        try:
            centroid = np.asarray(source_lmk, dtype=np.float32).reshape(-1, 2).mean(0)
            return float(centroid[0]), float(centroid[1])
        except Exception:
            return 0.0, 0.0

    def _recast_match_face_slot(
        self, state: dict, cx: float, cy: float, tol: float = 120.0
    ) -> int | None:
        best_key = None
        best_dist = tol
        for k, entry in state.items():
            pcx, pcy = entry[0], entry[1]
            dist = ((pcx - cx) ** 2 + (pcy - cy) ** 2) ** 0.5
            if dist <= best_dist:
                best_dist = dist
                best_key = k
        return best_key

    def _get_or_capture_recast_exp_ref(
        self,
        cx: float,
        cy: float,
        exp_d: torch.Tensor,
        use_ref: bool,
    ) -> torch.Tensor | None:
        """Return stored ref or capture ``exp_d`` from the first driver frame."""
        if not use_ref:
            return None

        best_key = self._recast_match_face_slot(self._recast_driver_exp_ref, cx, cy)
        if best_key is not None:
            return self._recast_driver_exp_ref[best_key][2]

        ref = exp_d.detach().clone().cpu()
        key = max(self._recast_driver_exp_ref.keys(), default=-1) + 1
        self._recast_driver_exp_ref[key] = (cx, cy, ref)

        if len(self._recast_driver_exp_ref) > 16:
            self._recast_driver_exp_ref.clear()
            self._recast_driver_exp_ref[0] = (cx, cy, ref)

        return ref

    def _recast_smooth_exp(
        self, exp_d: torch.Tensor, source_lmk, strength: float
    ) -> torch.Tensor:
        """Temporally smooth the driving expression with a per-face EMA.

        State is matched to the *nearest previous face centroid* within a
        tolerance (not an exact grid bucket), so a moving face keeps tracking
        its own EMA frame-to-frame instead of losing it whenever it drifts
        across a grid boundary.
        ``strength`` in [0,1] is the weight given to the previous estimate
        (0 = no smoothing, higher = smoother/more lag).
        """
        strength = max(0.0, min(1.0, float(strength)))
        if strength <= 0.0:
            return exp_d

        cx, cy = self._recast_face_centroid(source_lmk)
        best_key = self._recast_match_face_slot(self._recast_exp_state, cx, cy)

        if best_key is not None:
            _pcx, _pcy, prev = self._recast_exp_state[best_key]
            if prev.shape == exp_d.shape:
                smoothed = prev.to(exp_d.device) * strength + exp_d * (1.0 - strength)
            else:
                smoothed = exp_d
            key = best_key
        else:
            smoothed = exp_d
            key = max(self._recast_exp_state.keys(), default=-1) + 1

        self._recast_exp_state[key] = (cx, cy, smoothed.detach().clone())

        if len(self._recast_exp_state) > 16:
            self._recast_exp_state.clear()
            self._recast_exp_state[0] = (cx, cy, smoothed.detach().clone())

        return smoothed

    @timed("Expression Restorer")
    def apply_perform_recast(
        self,
        driving: torch.Tensor,
        target: torch.Tensor,
        parameters: dict,
        driving_kps: np.ndarray = None,
        control: dict | None = None,
    ) -> torch.Tensor:
        """Transfer expression onto the swapped face using PerformRecast.

        This is the "Recast" mode of the Face Expression Restorer. Unlike the
        LivePortrait path it uses the PerformRecast 49-keypoint sub-networks
        (appearance F, motion M, warping W, SPADE generator G) and composes the
        expression with either the Enhancement (additive delta) or Replacement
        (absolute driving expression with source-side identity blending) mode.

        Args:
            driving: The original pre-swap face tensor (source of expression).
            target: The swapped face tensor (identity/pose to preserve).
            parameters: Dictionary containing UI parameters.
            driving_kps: Optional pre-computed 203-point driving landmarks.

        Returns:
            torch.Tensor: The expression-recast face image (float32, [0,255]).
        """
        import contextlib

        recast = self.models_processor.perform_recast

        # Use the current stream (see apply_face_expression_restorer for why a
        # per-frame cuda.Stream() fragments the allocator).
        local_stream = (
            torch.cuda.current_stream() if torch.cuda.is_available() else None
        )
        stream_context = (
            torch.cuda.stream(local_stream)
            if local_stream
            else contextlib.nullcontext()
        )

        # Eagerly load (and build TensorRT engines for) all four sub-networks so
        # the build dialog is shown for every PerformRecast model, not just the
        # ones that happen to need a lazy first-run build.
        recast.prewarm()

        with stream_context, torch.inference_mode():
            use_mean_eyes = (control or {}).get("LandmarkMeanEyesToggle", False)

            mode = parameters.get("RecastModeSelection", "Enhancement")
            if isinstance(mode, str):
                mode = mode.strip()
            factor = float(parameters.get("RecastExpressionFactorDecimalSlider", 1.0))
            region = parameters.get("RecastAnimationRegionSelection", "all")
            eye_weight = float(
                parameters.get("RecastEyeDrivingWeightDecimalSlider", 0.7)
            )
            lip_weight = float(
                parameters.get("RecastLipDrivingWeightDecimalSlider", 0.8)
            )
            brows_weight = parameters.get("RecastBrowsDrivingWeightDecimalSlider", None)
            if brows_weight is not None:
                brows_weight = float(brows_weight)
            smooth_on = parameters.get("RecastExpressionSmoothToggle", False)
            smooth_strength = float(
                parameters.get("RecastSmoothStrengthDecimalSlider", 0.5)
            )
            feather_amount = float(
                parameters.get("RecastPasteBackFeatherDecimalSlider", 0.0)
            )
            structural_blend = float(
                parameters.get("RecastRelativeStructuralBlendDecimalSlider", 0.50)
            )

            # Dedicated Recast crop scale, independent of the shared expression
            # crop used by Simple/Advanced (LivePortrait) modes. Falls back to
            # the shared slider so existing sessions keep working.
            crop_scale = parameters.get("RecastCropScaleDecimalSlider", None)
            if crop_scale is None:
                crop_scale = parameters.get(
                    "FaceExpressionCropScaleBothDecimalSlider", 2.3
                )
            crop_scale = float(crop_scale)
            vy_ratio = parameters.get("FaceExpressionVYRatioBothDecimalSlider", -0.125)
            interp_mode = (
                self.interpolation_expression_faceeditor_back
                if self.interpolation_expression_faceeditor_back is not None
                else v2.InterpolationMode.BILINEAR
            )

            # Detection bboxes derived from actual tensor size (not hardcoded
            # to 512). In VR180 mode the face tensor is not guaranteed to be
            # exactly 512×512, and a mismatched bbox produced bad landmarks.
            d_h, d_w = int(driving.shape[-2]), int(driving.shape[-1])

            # --- DRIVING FACE (source of expression) ---
            if driving_kps is not None and not np.all(driving_kps == 0):
                driving_lmk_crop = driving_kps
            else:
                _, driving_lmk_crop, _ = self.models_processor.run_detect_landmark(
                    driving,
                    bbox=np.array([0, 0, d_w, d_h], dtype=np.float32),
                    det_kpss=[],
                    detect_mode="203",
                    score=0.5,
                    from_points=False,
                    use_mean_eyes=use_mean_eyes,
                )

            if driving_lmk_crop is None or (
                hasattr(driving_lmk_crop, "__len__") and len(driving_lmk_crop) == 0
            ):
                return target

            driving_face_512, _, _ = faceutil.warp_face_by_face_landmark_x(
                driving,
                driving_lmk_crop,
                dsize=512,
                scale=crop_scale,
                vy_ratio=vy_ratio,
                interpolation=interp_mode,
                # Replicate edge pixels instead of filling out-of-bounds samples
                # with black — prevents all-black face crops when the crop window
                # extends past the image (VR180 black-crop bug).
                padding_mode="border",
            )
            driving_face_256 = self.t256_face(driving_face_512)
            x_d_info = recast.motion(driving_face_256)
            exp_d = x_d_info["exp"]

            # --- TARGET FACE (identity / pose to preserve) ---
            target = target.clamp(0, 255).type(torch.uint8)
            t_h, t_w = int(target.shape[-2]), int(target.shape[-1])
            _, source_lmk, _ = self.models_processor.run_detect_landmark(
                target,
                bbox=np.array([0, 0, t_w, t_h], dtype=np.float32),
                det_kpss=None,
                detect_mode="203",
                score=0.5,
                from_points=False,
                use_mean_eyes=use_mean_eyes,
            )
            if source_lmk is None or (
                hasattr(source_lmk, "__len__") and len(source_lmk) == 0
            ):
                return target.type(torch.float32)

            target_face_512, M_o2c, M_c2o = faceutil.warp_face_by_face_landmark_x(
                target,
                source_lmk,
                dsize=512,
                scale=crop_scale,
                vy_ratio=vy_ratio,
                interpolation=interp_mode,
                padding_mode="border",
            )
            target_face_256 = self.t256_face(target_face_512)

            # Source motion + appearance. Appearance (F) takes the 512 crop.
            x_s_info = recast.motion(target_face_256)
            source_info = recast.build_source_info(x_s_info)
            f_s = recast.extract_appearance(target_face_512)

            driver_ref_enabled = _recast_driver_ref_enabled(parameters)
            use_driver_ref = driver_ref_enabled and mode == "Enhancement"
            cx, cy = self._recast_face_centroid(source_lmk)
            exp_ref = self._get_or_capture_recast_exp_ref(
                cx, cy, exp_d, use_driver_ref
            )

            # Enhancement: smooth the relative expression delta (upstream smooths
            # the relative sequence). Replacement: smooth absolute exp_d.
            exp_for_compose = exp_d
            compose_exp_ref: torch.Tensor | None = None
            if use_driver_ref and exp_ref is not None:
                exp_d_rel = exp_d - exp_ref.to(exp_d.device)
                if smooth_on:
                    exp_d_rel = self._recast_smooth_exp(
                        exp_d_rel, source_lmk, smooth_strength
                    )
                exp_for_compose = exp_d_rel + exp_ref.to(exp_d.device)
                compose_exp_ref = exp_ref
            elif smooth_on:
                exp_for_compose = self._recast_smooth_exp(
                    exp_d, source_lmk, smooth_strength
                )

            # --- COMPOSE + GENERATE ---
            x_d_i = recast.compose_driven_keypoints(
                source_info,
                exp_for_compose,
                mode=mode,
                factor=factor,
                region=region,
                eye_driving_weight=eye_weight,
                lip_driving_weight=lip_weight,
                exp_ref=compose_exp_ref,
                structural_blend=structural_blend,
                brows_driving_weight=brows_weight,
            )
            out = recast.warp_decode(f_s, source_info["x_s"], x_d_i)
            out = torch.squeeze(out)

            # --- DEGENERATE-OUTPUT GUARD ---
            # The generator can emit an all-black (or NaN/Inf) frame when it is
            # fed an out-of-distribution crop (too-tight scale, extreme pose in
            # fp16). Rather than paste a black face into the result, fall back to
            # the un-recast swap for this frame.
            if not torch.isfinite(out).all() or ((out < 0.02).float().mean() > 0.9):
                return target.type(torch.float32)
            out = out.clamp_(0, 1)

            # --- PASTE BACK ---
            # Optionally feather the crop border so the recast face blends into
            # the surrounding swap instead of showing a hard 512-crop seam.
            if feather_amount > 0.0:
                fade = max(1, int(round(feather_amount * 256)))
                paste_mask = faceutil.create_faded_inner_mask(
                    (out.shape[1], out.shape[2]),
                    border_thickness=0,
                    fade_thickness=fade,
                    blur_radius=3,
                    device=out.device,
                ).unsqueeze(0)
                tgt01 = (target_face_512.to(out.dtype) / 255.0).clamp_(0, 1)
                out = out * paste_mask + tgt01 * (1.0 - paste_mask)

            dsize = (target.shape[1], target.shape[2])
            out = self._apply_kornia_warp(out, M_c2o, dsize)
            out = out.mul_(255.0).clamp_(0, 255)

        # Sync the stream safely (mirrors apply_face_expression_restorer).
        if local_stream:
            local_stream.synchronize()

        out = out.type(torch.float32)
        return out

    @timed("Face Editor")
    def swap_edit_face_core(
        self,
        img: torch.Tensor,
        swap_restorecalc: torch.Tensor,
        parameters: dict,
        control: dict,
        **kwargs,
    ) -> torch.Tensor:
        """
        Applies Face Editor manipulations (Pose, Gaze, Expression) to the face via manual sliders.
        Optimized: Centralized GPU warp pasting.

        Args:
            img: The original image/frame.
            swap_restorecalc: The reference face for detection.
            parameters: Global parameters dictionary.
            control: UI control dictionary.

        Returns:
            torch.Tensor: The manipulated face image.
        """
        use_mean_eyes = control.get("LandmarkMeanEyesToggle", False)
        interp_mode = (
            self.interpolation_expression_faceeditor_back
            if self.interpolation_expression_faceeditor_back is not None
            else v2.InterpolationMode.BILINEAR
        )

        if parameters["FaceEditorEnableToggle"]:
            # SETUP THE ASYNCHRONOUS CONTEXT
            import contextlib

            local_stream = (
                torch.cuda.current_stream() if torch.cuda.is_available() else None
            )
            stream_context = (
                torch.cuda.stream(local_stream)
                if local_stream
                else contextlib.nullcontext()
            )

            with stream_context:
                init_source_eye_ratio = 0.0
                init_source_lip_ratio = 0.0

                # Detection
                _, lmk_crop, _ = self.models_processor.run_detect_landmark(
                    swap_restorecalc,
                    bbox=np.array([0, 0, 512, 512]),
                    det_kpss=[],
                    detect_mode="203",
                    score=0.5,
                    from_points=False,
                    use_mean_eyes=use_mean_eyes,
                )
                source_eye_ratio = faceutil.calc_eye_close_ratio(lmk_crop[None])
                source_lip_ratio = faceutil.calc_lip_close_ratio(lmk_crop[None])
                init_source_eye_ratio = round(float(source_eye_ratio.mean()), 2)
                init_source_lip_ratio = round(float(source_lip_ratio[0][0]), 2)

                # Prepare Image
                original_face_512, M_o2c, M_c2o = faceutil.warp_face_by_face_landmark_x(
                    img,
                    lmk_crop,
                    dsize=512,
                    scale=parameters["FaceEditorCropScaleDecimalSlider"],
                    vy_ratio=parameters["FaceEditorVYRatioDecimalSlider"],
                    interpolation=interp_mode,
                )

                original_face_256 = self.t256_face(original_face_512)

                # Extract features
                x_s_info = self.models_processor.lp_motion_extractor(
                    original_face_256, parameters["FaceEditorTypeSelection"]
                )

                # --- OPTIMIZED 3D ROTATION COMPOSITION ---
                # 1. Get the original 3D rotation matrix of the target face
                R_s_original = faceutil.get_rotation_matrix(
                    x_s_info["pitch"], x_s_info["yaw"], x_s_info["roll"]
                )

                # 2. Extract slider deltas as tensors
                device = self.models_processor.device
                delta_pitch = torch.tensor(
                    [[parameters["HeadPitchSlider"]]],
                    dtype=torch.float32,
                    device=device,
                )
                delta_yaw = torch.tensor(
                    [[parameters["HeadYawSlider"]]], dtype=torch.float32, device=device
                )
                delta_roll = torch.tensor(
                    [[parameters["HeadRollSlider"]]], dtype=torch.float32, device=device
                )

                # 3. Create a rotation matrix strictly for the user's manual adjustments
                R_sliders = faceutil.get_rotation_matrix(
                    delta_pitch, delta_yaw, delta_roll
                )

                # 4. Compose rotations via Matrix Multiplication (R_new = R_sliders @ R_original)
                # This completely eliminates Euler addition distortion (Gimbal Lock) on extreme angles.
                R_d_new = R_sliders @ R_s_original

                f_s_user = self.models_processor.lp_appearance_feature_extractor(
                    original_face_256, parameters["FaceEditorTypeSelection"]
                )
                x_s_user = faceutil.transform_keypoint(x_s_info)

                # --- Create Tensors from Manual Sliders ---
                mov_x = torch.tensor(parameters["XAxisMovementDecimalSlider"]).to(
                    device
                )
                mov_y = torch.tensor(parameters["YAxisMovementDecimalSlider"]).to(
                    device
                )
                mov_z = torch.tensor(parameters["ZAxisMovementDecimalSlider"]).to(
                    device
                )

                eyeball_direction_x = torch.tensor(
                    parameters["EyeGazeHorizontalDecimalSlider"]
                ).to(device)
                eyeball_direction_y = torch.tensor(
                    parameters["EyeGazeVerticalDecimalSlider"]
                ).to(device)
                wink = torch.tensor(parameters["EyeWinkDecimalSlider"]).to(device)
                eyebrow = torch.tensor(parameters["EyeBrowsDirectionDecimalSlider"]).to(
                    device
                )

                smile = torch.tensor(parameters["MouthSmileDecimalSlider"]).to(device)
                lip_variation_zero = torch.tensor(
                    parameters["MouthPoutingDecimalSlider"]
                ).to(device)
                lip_variation_one = torch.tensor(
                    parameters["MouthPursingDecimalSlider"]
                ).to(device)
                lip_variation_two = torch.tensor(
                    parameters["MouthGrinDecimalSlider"]
                ).to(device)
                lip_variation_three = torch.tensor(
                    parameters["LipsCloseOpenSlider"]
                ).to(device)

                x_c_s = x_s_info["kp"]
                delta_new = x_s_info["exp"]
                scale_new = x_s_info["scale"]
                t_new = x_s_info["t"]

                # Calculate New Rotation Matrix
                # R_d_new = (R_d_user @ R_s_user.permute(0, 2, 1)) @ R_s_user

                # --- Apply Modifications to Expression Delta ---
                if eyeball_direction_x != 0 or eyeball_direction_y != 0:
                    delta_new = faceutil.update_delta_new_eyeball_direction(
                        eyeball_direction_x, eyeball_direction_y, delta_new
                    )
                if smile != 0:
                    delta_new = faceutil.update_delta_new_smile(smile, delta_new)
                if wink != 0:
                    delta_new = faceutil.update_delta_new_wink(wink, delta_new)
                if eyebrow != 0:
                    delta_new = faceutil.update_delta_new_eyebrow(eyebrow, delta_new)
                if lip_variation_zero != 0:
                    delta_new = faceutil.update_delta_new_lip_variation_zero(
                        lip_variation_zero, delta_new
                    )
                if lip_variation_one != 0:
                    delta_new = faceutil.update_delta_new_lip_variation_one(
                        lip_variation_one, delta_new
                    )
                if lip_variation_two != 0:
                    delta_new = faceutil.update_delta_new_lip_variation_two(
                        lip_variation_two, delta_new
                    )
                if lip_variation_three != 0:
                    delta_new = faceutil.update_delta_new_lip_variation_three(
                        lip_variation_three, delta_new
                    )
                if mov_x != 0:
                    delta_new = faceutil.update_delta_new_mov_x(-mov_x, delta_new)
                if mov_y != 0:
                    delta_new = faceutil.update_delta_new_mov_y(mov_y, delta_new)

                # Calculate final driving keypoints
                x_d_new = mov_z * scale_new * (x_c_s @ R_d_new + delta_new) + t_new
                eyes_delta, lip_delta = None, None

                # --- Retargeting Sliders (Opening/Closing) ---
                input_eye_ratio = max(
                    min(
                        init_source_eye_ratio
                        + parameters["EyesOpenRatioDecimalSlider"],
                        0.80,
                    ),
                    0.00,
                )
                if input_eye_ratio != init_source_eye_ratio:
                    combined_eye_ratio_tensor = faceutil.calc_combined_eye_ratio(
                        [[float(input_eye_ratio)]],
                        lmk_crop,
                        device=self.models_processor.device,
                    )
                    eyes_delta = self.models_processor.lp_retarget_eye(
                        x_s_user,
                        combined_eye_ratio_tensor,
                        parameters["FaceEditorTypeSelection"],
                    )

                input_lip_ratio = max(
                    min(
                        init_source_lip_ratio
                        + parameters["LipsOpenRatioDecimalSlider"],
                        0.80,
                    ),
                    0.00,
                )
                if input_lip_ratio != init_source_lip_ratio:
                    combined_lip_ratio_tensor = faceutil.calc_combined_lip_ratio(
                        [[float(input_lip_ratio)]],
                        lmk_crop,
                        device=self.models_processor.device,
                    )
                    lip_delta = self.models_processor.lp_retarget_lip(
                        x_s_user,
                        combined_lip_ratio_tensor,
                        parameters["FaceEditorTypeSelection"],
                    )

                # Add retargeting deltas to the main motion
                x_d_new = (
                    x_d_new
                    + (eyes_delta if eyes_delta is not None else 0)
                    + (lip_delta if lip_delta is not None else 0)
                )

                # Optional Stitching
                flag_stitching_retargeting_input: bool = kwargs.get(
                    "flag_stitching_retargeting_input", True
                )
                if flag_stitching_retargeting_input:
                    x_d_new = self.models_processor.lp_stitching(
                        x_s_user, x_d_new, parameters["FaceEditorTypeSelection"]
                    )

                # Generate Image
                out = self.models_processor.lp_warp_decode(
                    f_s_user, x_s_user, x_d_new, parameters["FaceEditorTypeSelection"]
                )
                out = torch.squeeze(out)
                out = out.clamp_(0, 1)

                # --- POST-PROCESSING (Paste Back) ---
                dsize = (img.shape[1], img.shape[2])
                out = self._apply_kornia_warp(out, M_c2o, dsize)

                img = out
                img = img.mul_(255.0).clamp_(0, 255).type(torch.float32)

            # Sync the stream safely
            if local_stream:
                local_stream.synchronize()

        return img

    @timed("Face Editor")
    def swap_edit_face_core_makeup(
        self,
        img: torch.Tensor,
        kps: np.ndarray,
        parameters: dict,
        control: dict,
        **kwargs,
    ) -> torch.Tensor:
        """
        Applies digital makeup to the face using face parser masks.

        Args:
            img: The original image tensor.
            kps: Keypoints of the face.
            parameters: Global parameters dictionary.
            control: Control settings dictionary.

        Returns:
            torch.Tensor: Image with makeup applied.
        """
        if (
            parameters["FaceMakeupEnableToggle"]
            or parameters["HairMakeupEnableToggle"]
            or parameters["EyeBrowsMakeupEnableToggle"]
            or parameters["LipsMakeupEnableToggle"]
        ):
            if kps is not None and len(kps) >= 5:
                lmk_crop = kps
            else:
                return img

            # Use the interpolation mode passed from FrameWorker, or default to BILINEAR
            interp_mode = (
                self.interpolation_expression_faceeditor_back
                if self.interpolation_expression_faceeditor_back is not None
                else v2.InterpolationMode.BILINEAR
            )

            # Prepare Image
            original_face_512, M_o2c, M_c2o = faceutil.warp_face_by_face_landmark_x(
                img,
                lmk_crop,
                dsize=512,
                scale=parameters["FaceEditorCropScaleDecimalSlider"],
                vy_ratio=parameters["FaceEditorVYRatioDecimalSlider"],
                interpolation=interp_mode,
            )

            # 1. The call generates both the makeup image AND the exact mask from FaceParser
            out, mask_out = self.models_processor.apply_face_makeup(
                original_face_512, parameters
            )

            # 2. Failsafe: Ensure the output tensor remains exactly 512x512
            if out.shape[-1] != 512:
                out = v2.Resize((512, 512), antialias=True)(out)

            # 3. Quality & Safety Fix: We use the TRUE makeup mask (mask_out)
            # instead of the generic LivePortrait square mask to preserve original skin quality.
            if mask_out is None:
                mask_out = torch.ones(
                    (1, 512, 512), dtype=torch.float32, device=out.device
                )
            elif mask_out.shape[-1] != 512:
                mask_out = v2.Resize((512, 512), antialias=True)(mask_out)

            # 4. Soften the image and blur the mask edges for smooth blending
            out = torch.clamp(torch.div(out, 255.0), 0, 1).type(torch.float32)
            gauss = v2.GaussianBlur(kernel_size=5 * 2 + 1, sigma=(5 + 1) * 0.2)
            mask_crop = gauss(mask_out)

            # 5. Final pasting: Only the makeup pixels are pasted, keeping the original skin intact
            img = faceutil.paste_back_adv(out, M_c2o, img, mask_crop)

        return img

    @timed("Face Shaping")
    @torch.no_grad()
    def apply_face_shaping_gpu(
        self, img: torch.Tensor, kps: np.ndarray, parameters: dict
    ) -> torch.Tensor:
        """
        Pure PyTorch implementation of 2D Mesh Deformation for Face Shaping.
        Uses F.grid_sample to warp the tensor based on morphological coordinate offsets.
        Runs entirely on the GPU to prevent host-to-device bottlenecks.
        """
        if not parameters.get("FaceShapingEnableToggle", False):
            return img

        device = img.device
        _, H, W = img.shape
        cache_key = (H, W, str(device))

        if self._shaping_cache is None or self._shaping_cache.get("key") != cache_key:
            y, x = torch.meshgrid(
                torch.arange(H, device=device, dtype=torch.float32),
                torch.arange(W, device=device, dtype=torch.float32),
                indexing="ij",
            )

            face_center_x = float(W / 2.0)
            face_center_y = float(H / 2.0)

            x_diff = x - face_center_x
            y_diff = y - face_center_y

            margin_x = float(W * 0.10)
            margin_y = float(H * 0.10)
            x_dist = torch.min(x, W - 1.0 - x) / margin_x
            y_dist = torch.min(y, H - 1.0 - y) / margin_y
            edge_mask = torch.clamp(x_dist, 0.0, 1.0) * torch.clamp(y_dist, 0.0, 1.0)
            edge_mask = edge_mask * edge_mask * (3.0 - 2.0 * edge_mask)

            self._shaping_cache = {
                "key": cache_key,
                "x": x,
                "y": y,
                "x_diff": x_diff,
                "y_diff": y_diff,
                "edge_mask": edge_mask,
            }

        static_x = self._shaping_cache["x"]
        static_y = self._shaping_cache["y"]
        x_diff = self._shaping_cache["x_diff"]
        y_diff = self._shaping_cache["y_diff"]
        edge_mask = self._shaping_cache["edge_mask"]

        map_x = static_x.clone()
        map_y = static_y.clone()

        eyes_y = float((kps[0, 1] + kps[1, 1]) / 2.0)
        nose_y = float(kps[2, 1])
        mouth_y = float((kps[3, 1] + kps[4, 1]) / 2.0)

        eye_dist = float(np.linalg.norm(kps[0] - kps[1]))
        face_width = eye_dist * 2.5
        face_height = face_width * 1.3

        eyes_prot_range = face_height * 0.12
        nose_prot_range = face_height * 0.15
        mouth_prot_range = face_height * 0.12

        eyes_mask = torch.exp(-((static_y - eyes_y) ** 2) / (2 * eyes_prot_range**2))
        nose_mask = torch.exp(-((static_y - nose_y) ** 2) / (2 * nose_prot_range**2))
        mouth_mask = torch.exp(-((static_y - mouth_y) ** 2) / (2 * mouth_prot_range**2))

        features_x_range = face_width * 0.25
        features_x_mask = torch.exp(-(x_diff**2) / (2 * features_x_range**2))
        features_protection = (eyes_mask + nose_mask + mouth_mask) * features_x_mask

        deformation_mask = 1.0 - torch.clamp(features_protection, 0.0, 1.0)
        final_mask = deformation_mask * edge_mask

        val_face_slim = float(parameters.get("FaceShapingFaceSlimSlider", 50))
        if abs(val_face_slim - 50.0) > 1:
            slim_power = ((val_face_slim - 50.0) / 50.0) * 0.4
            vertical_range = face_height * 0.35
            y_weight = torch.exp(-((static_y - nose_y) ** 2) / (2 * vertical_range**2))
            optimal_dist = face_width * 0.35
            x_weight = torch.exp(
                -((torch.abs(x_diff) - optimal_dist) ** 2)
                / (2 * (face_width * 0.15) ** 2)
            )
            map_x -= x_diff * slim_power * (y_weight * x_weight * final_mask)

        val_chin_slim = float(parameters.get("FaceShapingChinSlimSlider", 50))
        if abs(val_chin_slim - 50.0) > 1:
            chin_power = ((val_chin_slim - 50.0) / 50.0) * 0.5
            cheek_center_y = mouth_y + mouth_prot_range * 0.5
            vertical_range = face_height * 0.25
            optimal_dist = face_width * 0.25
            y_weight = torch.exp(
                -((static_y - cheek_center_y) ** 2) / (2 * vertical_range**2)
            )
            x_weight = torch.exp(
                -((torch.abs(x_diff) - optimal_dist) ** 2)
                / (2 * (face_width * 0.12) ** 2)
            )
            map_x -= x_diff * chin_power * (y_weight * x_weight * final_mask)

        val_forehead = float(parameters.get("FaceShapingForeheadSlider", 50))
        if abs(val_forehead - 50.0) > 1:
            forehead_power = ((val_forehead - 50.0) / 50.0) * 0.4
            forehead_end = eyes_y - eyes_prot_range
            y_ratio = (forehead_end - static_y) / max(forehead_end, 1.0)
            y_gradient = torch.clamp(y_ratio, 0.0, 1.0)
            y_gradient = y_gradient * y_gradient * (3.0 - 2.0 * y_gradient)
            x_weight = torch.exp(-(x_diff**2) / (2 * (face_width * 0.45) ** 2))
            forehead_mask = (
                (static_y < forehead_end).float() * y_gradient * x_weight * final_mask
            )
            max_deform = face_height * 0.2
            map_y -= torch.clamp(
                y_diff * forehead_power * forehead_mask, -max_deform, max_deform
            )

        val_chin_length = float(parameters.get("FaceShapingChinLengthSlider", 50))
        if abs(val_chin_length - 50.0) > 1:
            length_power = ((val_chin_length - 50.0) / 50.0) * 0.3
            chin_start = mouth_y + mouth_prot_range
            chin_region = (static_y > chin_start).float()
            y_ratio = (static_y - chin_start) / max(H - chin_start, 1.0)
            y_gradient = torch.clamp(y_ratio, 0.0, 1.0)
            y_gradient = y_gradient * y_gradient * (3.0 - 2.0 * y_gradient)
            x_weight = torch.exp(-(x_diff**2) / (2 * (face_width * 0.4) ** 2))
            chin_mask = (
                chin_region * y_gradient * x_weight * final_mask * (1.0 - mouth_mask)
            )
            max_deform = face_height * 0.15
            map_y -= torch.clamp(
                y_diff * length_power * chin_mask, -max_deform, max_deform
            )

        val_face_length = float(parameters.get("FaceShapingFaceLengthSlider", 50))
        if abs(val_face_length - 50.0) > 1:
            length_power = ((val_face_length - 50.0) / 50.0) * 0.3
            top_area = (static_y < (eyes_y - eyes_prot_range)).float()
            bottom_area = (static_y > (mouth_y + mouth_prot_range)).float()

            top_ratio = (eyes_y - eyes_prot_range - static_y) / max(eyes_y, 1.0)
            top_mask = top_area * torch.clamp(top_ratio, 0.0, 1.0) * final_mask

            bottom_ratio = (static_y - (mouth_y + mouth_prot_range)) / max(
                H - mouth_y, 1.0
            )
            bottom_mask = bottom_area * torch.clamp(bottom_ratio, 0.0, 1.0) * final_mask

            x_weight = torch.exp(-(x_diff**2) / (2 * (face_width * 0.4) ** 2))
            y_offset = y_diff * length_power * x_weight * (top_mask + bottom_mask)
            map_y -= torch.clamp(y_offset, -face_height * 0.15, face_height * 0.15)

        grid_x_norm = (map_x / (W - 1)) * 2.0 - 1.0
        grid_y_norm = (map_y / (H - 1)) * 2.0 - 1.0

        grid = torch.stack((grid_x_norm, grid_y_norm), dim=-1).unsqueeze(0)

        import torch.nn.functional as F

        # CUDA grid_sampler has no Byte/uint8 kernel. The aligned crop stays
        # uint8 until swap_core promotes it, and pre-swap shaping runs on that crop.
        src_dtype = img.dtype
        img_f = img if src_dtype == torch.float32 else img.float()
        img_warped = F.grid_sample(
            img_f.unsqueeze(0),
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=True,
        ).squeeze(0)

        if src_dtype == torch.uint8:
            img_warped = img_warped.round_().clamp_(0, 255).to(torch.uint8)
        elif img_warped.dtype != src_dtype:
            img_warped = img_warped.to(src_dtype)

        return img_warped
