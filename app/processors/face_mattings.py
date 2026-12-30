"""Semantic target-hair protection using FaceParser labels and optional MODNet alpha."""

from typing import TYPE_CHECKING, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import v2

from app.helpers.hair_mask_smoother import (
    SMOOTH_SIZE,
    HairFace,
    HairFrame,
    HairMaskSmoother,
)
from app.processors.step_times import timed

if TYPE_CHECKING:
    from app.processors.models_processor import ModelsProcessor

MODNET_MODEL_NAME = "MODNet"
_MODNET_INPUT_SIZE = 512
HAIR_MATTING_FACEPARSER_ONLY = "FaceParser only"


class FaceMattings:
    """Runs MODNet and converts its matte into swap-mask adjustments."""

    def __init__(
        self,
        models_processor: "ModelsProcessor",
        function_worker=None,
    ):
        self.models_processor = models_processor
        self.function_worker = function_worker
        self.active_models: set[str] = set()
        self._warned = False

    def unload_models(self) -> None:
        """Unloads MODNet via the central processor."""
        with self.models_processor.model_lock:
            for model_name in list(self.active_models):
                self.models_processor.unload_model(model_name)
            self.active_models.clear()

    def _bind_device(self) -> tuple[str, int]:
        """ORT device string and id. Tests may stub device_type directly."""
        mp = self.models_processor
        getter = getattr(mp, "get_ort_bind_device_type", None)
        if callable(getter):
            device_type = getter()
            if device_type == "cuda":
                device_id = int(mp.get_ort_bind_input_cuda_device_id())
            else:
                device_id = 0
            return device_type, device_id
        return mp.device_type, int(mp.binding_device_id)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    @torch.no_grad()
    def run_modnet(self, img_chw: torch.Tensor) -> torch.Tensor | None:
        """
        Runs MODNet on a CHW RGB tensor (float or uint8, 0-255, any size).

        Returns:
            Alpha matte as (1, H, W) float32 in [0, 1] at the input's spatial
            size, or None if the model is unavailable or inference failed.
        """
        if (
            img_chw is None
            or img_chw.dim() != 3
            or img_chw.shape[0] != 3
            or min(img_chw.shape[-2:]) <= 0
        ):
            return None

        ort_session = self.models_processor.models.get(MODNET_MODEL_NAME)
        if not ort_session:
            ort_session = self.models_processor.load_model(MODNET_MODEL_NAME)
        if not ort_session:
            if not self._warned:
                print(
                    "[WARN] MODNet model not available. Run "
                    "'python download_models.py' to install "
                    "model_assets/modnet_photographic_portrait_matting.onnx"
                )
                self._warned = True
            return None
        with self.models_processor.model_lock:
            self.active_models.add(MODNET_MODEL_NAME)

        _, in_h, in_w = img_chw.shape
        device_type, device_id = self._bind_device()
        try:
            x = img_chw.to(device=self.models_processor.device, dtype=torch.float32)
            if (in_h, in_w) != (_MODNET_INPUT_SIZE, _MODNET_INPUT_SIZE):
                x = v2.functional.resize(
                    x.unsqueeze(0),
                    [_MODNET_INPUT_SIZE, _MODNET_INPUT_SIZE],
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=True,
                ).squeeze(0)
            # Mean/scale 127.5 -> [-1, 1]. A new tensor so the source crop stays intact.
            x = x.sub(127.5).div(127.5).unsqueeze(0).contiguous()

            matte = torch.empty(
                (1, 1, _MODNET_INPUT_SIZE, _MODNET_INPUT_SIZE),
                dtype=torch.float32,
                device=self.models_processor.device,
            ).contiguous()

            io_binding = ort_session.io_binding()
            io_binding.clear_binding_inputs()
            io_binding.clear_binding_outputs()
            io_binding.bind_input(
                name="input",
                device_type=device_type,
                device_id=device_id,
                element_type=np.float32,
                shape=tuple(x.shape),
                buffer_ptr=x.data_ptr(),
            )
            io_binding.bind_output(
                name="output",
                device_type=device_type,
                device_id=device_id,
                element_type=np.float32,
                shape=tuple(matte.shape),
                buffer_ptr=matte.data_ptr(),
            )
            self._run_model_with_lazy_build_check(ort_session, io_binding)
        except Exception as e:  # noqa: BLE001 -- optional provider failures must preserve the crop
            print(f"[WARN] MODNet inference failed: {e}")
            return None

        if not torch.isfinite(matte).all():
            return None
        matte = matte.clamp_(0.0, 1.0)
        if (in_h, in_w) != (_MODNET_INPUT_SIZE, _MODNET_INPUT_SIZE):
            matte = v2.functional.resize(
                matte,
                [in_h, in_w],
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=True,
            )
        return matte.squeeze(0)  # (1, H, W)

    def _run_model_with_lazy_build_check(self, ort_session, io_binding) -> None:
        """TensorRT lazy-build dialog handling, mirroring FaceRestorers."""
        is_lazy_build: bool = self.models_processor.check_and_clear_pending_build(
            MODNET_MODEL_NAME
        )
        if is_lazy_build:
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                "Performing first-run inference for:\nMODNet\n\nThis may take several minutes.",
            )
        try:
            self.models_processor.run_session_with_iobinding(ort_session, io_binding)
        finally:
            if is_lazy_build:
                self.models_processor.hide_build_dialog.emit()

    # ------------------------------------------------------------------
    # Hair region extraction and mask adjustment
    # ------------------------------------------------------------------
    def run_hair_labels(self, crop: torch.Tensor) -> torch.Tensor:
        crop = crop.to(device=self.models_processor.device, dtype=torch.float32)
        crop = F.interpolate(
            crop.unsqueeze(0), size=(512, 512), mode="bilinear", align_corners=False
        ).squeeze(0)
        labels = self.models_processor.face_masks._faceparser_labels(crop)
        with self.models_processor.model_lock:
            self.active_models.add("FaceParser")
        return labels

    @staticmethod
    def compute_hair_region(matte, labels, *, threshold=0.4, face_dilation_px=12):
        """Hair class 17, independently of swap coverage, gated by portrait alpha.

        Face dilation uses semantic skin/nose/eyes/brows/ears/mouth/neck labels;
        background and clothing must not erode hair.
        """
        labels = F.interpolate(
            labels.float().reshape(1, 1, *labels.shape[-2:]),
            size=matte.shape[-2:],
            mode="nearest",
        ).squeeze(0)
        hair = (labels == 17).float()
        face = ((labels >= 1) & (labels <= 14)).float()
        dilation = max(0, min(50, int(face_dilation_px)))
        if dilation:
            face = F.max_pool2d(
                face.unsqueeze(0), 2 * dilation + 1, 1, dilation
            ).squeeze(0)
        alpha = (matte.clamp(0, 1) - threshold).clamp(min=0) / max(1 - threshold, 1e-6)
        return hair * (1 - face) * alpha.clamp(0, 1)

    @staticmethod
    def _soft_blur(mask: torch.Tensor, feather_px: int) -> torch.Tensor:
        """Gaussian blur on a (1, H, W) mask; feather_px <= 0 returns input."""
        if feather_px <= 0:
            return mask
        k = int(2 * feather_px + 1)
        sigma = float(max(feather_px * 0.4, 1e-3))
        return v2.functional.gaussian_blur(
            mask.unsqueeze(0), kernel_size=[k, k], sigma=[sigma, sigma]
        ).squeeze(0)

    def _parsed_hair_protection(
        self,
        matte: torch.Tensor,
        target_face_crop: torch.Tensor,
        parameters: dict,
        threshold: float,
    ) -> torch.Tensor | None:
        """Feathered hair region (1, H, W) in [0, 1], at the matte's size."""
        labels = self.run_hair_labels(target_face_crop)
        if labels.ndim != 2 or not torch.isfinite(labels).all():
            return None
        hair = self.compute_hair_region(
            matte,
            labels.to(matte.device),
            threshold=threshold,
            face_dilation_px=int(parameters.get("HairMattingFaceDilationSlider", 12)),
        )
        # Blur the protection field, never the allowed coverage. Earlier
        # occluder and border exclusions remain upper bounds in both modes.
        return self._soft_blur(hair, self._feather(parameters)).clamp(0, 1)

    @staticmethod
    def _feather(parameters: dict) -> int:
        return max(0, min(50, int(parameters.get("HairMattingFeatherSlider", 6))))

    @staticmethod
    def _wants_hair_smoothing(parameters: dict) -> bool:
        return bool(
            parameters.get("HairMattingEnableToggle", False)
            and parameters.get("HairMattingTemporalSmoothToggle", False)
            and parameters.get("HairMattingSourceSelection")
            == HAIR_MATTING_FACEPARSER_ONLY
            and float(parameters.get("HairMattingStrengthSlider", 100)) > 0
        )

    @torch.no_grad()
    def publish_hair_mask(
        self,
        smoother: HairMaskSmoother,
        frame: HairFrame,
        target_face_crop: torch.Tensor,
        parameters: dict,
        kps_5: np.ndarray,
        track_id: int = -1,
    ) -> HairFace | None:
        """Parse the hair of a face early, so the next frame can build on it.

        The result goes to :meth:`apply_hair_matting`. None means the face has to
        be handled without smoothing.
        """
        try:
            if not self._wants_hair_smoothing(parameters):
                return None
            crop = target_face_crop.float()
            matte = torch.ones((1, *crop.shape[-2:]), device=crop.device)
            protection = self._parsed_hair_protection(
                matte, target_face_crop, parameters, 0.0
            )
            if protection is None:
                return None
            gray = (crop * crop.new_tensor([0.299, 0.587, 0.114]).view(3, 1, 1)).sum(
                0, keepdim=True
            )
            # One transfer for both. Plain arrays, so any GPU's worker can use them.
            small = F.interpolate(
                torch.stack((gray, protection)),
                size=(SMOOTH_SIZE, SMOOTH_SIZE),
                mode="area",
            )[:, 0]
            gray_np, mask_np = small.cpu().numpy()
            face = smoother.publish(
                frame,
                kps_5,
                track_id,
                gray_np.round().clip(0, 255).astype(np.uint8),
                mask_np,
            )
            face.protection = protection
            return face
        except Exception as e:  # noqa: BLE001 -- the unsmoothed pass still runs
            print(f"[WARN] Hair mask smoothing skipped: {e}")
            return None

    def _smoothed_protection(
        self,
        smoother: HairMaskSmoother,
        face: HairFace,
        stopped: Callable[[], bool] | None,
    ) -> torch.Tensor:
        raw = face.protection
        face.protection = None  # GPU memory: the history only needs the arrays
        smoothed = smoother.smoothed(face, stopped)
        if smoothed is None:
            return raw
        return (
            F.interpolate(
                torch.from_numpy(smoothed)[None, None].to(raw.device),
                size=raw.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            .squeeze(0)
            .clamp(0, 1)
        )

    @timed("Hair Matting")
    @torch.no_grad()
    def apply_hair_matting(
        self,
        swap_mask: torch.Tensor,
        target_face_crop: torch.Tensor,
        parameters: dict,
        smoother: HairMaskSmoother | None = None,
        hair_face: HairFace | None = None,
        stopped: Callable[[], bool] | None = None,
    ) -> torch.Tensor:
        """
        Adjusts a 512-space swap mask using the hair region of the aligned
        target crop. "FaceParser only" keeps the whole parsed hair region;
        otherwise MODNet alpha trims it.

        Args:
            swap_mask: (1, 512, 512) float swap mask at its final pipeline stage.
            target_face_crop: (3, 512, 512) aligned target face (0-255).
            parameters: per-face parameters dict; all keys read with defaults.
            smoother, hair_face: hair already parsed by :meth:`publish_hair_mask`,
                to be smoothed with the previous frames.
            stopped: tells whether to give up waiting for the previous frame.

        Returns:
            The adjusted swap mask. On any failure the input is returned
            unchanged, so the pass can only ever be a no-op, never a crash.
        """
        try:
            strength = float(parameters.get("HairMattingStrengthSlider", 100)) / 100
            if not np.isfinite(strength) or strength <= 0:
                return swap_mask
            if (
                swap_mask.ndim != 3
                or swap_mask.shape[0] != 1
                or not torch.isfinite(swap_mask).all()
            ):
                return swap_mask
            protection = None
            if (
                smoother is not None
                and hair_face is not None
                and hair_face.protection is not None
                and hair_face.protection.shape == swap_mask.shape
            ):
                protection = self._smoothed_protection(smoother, hair_face, stopped).to(
                    swap_mask.device
                )
            elif (
                parameters.get("HairMattingSourceSelection")
                == HAIR_MATTING_FACEPARSER_ONLY
            ):
                # The threshold belongs to MODNet's alpha: at 100% it would
                # cancel even a fully opaque matte.
                matte = torch.ones_like(swap_mask, dtype=torch.float32)
                threshold = 0.0
            else:
                matte = self.run_modnet(target_face_crop)
                if matte is None or matte.ndim != 3 or matte.shape[0] != 1:
                    return swap_mask
                if not torch.isfinite(matte).all():
                    return swap_mask
                matte = matte.to(device=swap_mask.device, dtype=torch.float32)
                matte = F.interpolate(
                    matte.unsqueeze(0),
                    size=swap_mask.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
                threshold = float(parameters.get("HairMattingThresholdSlider", 40))
                threshold = max(0, min(1, threshold / 100))
            if protection is None:
                protection = self._parsed_hair_protection(
                    matte, target_face_crop, parameters, threshold
                )
                if protection is None:
                    return swap_mask
            weight = (protection * min(strength, 1)).clamp(0, 1)
            if parameters.get("HairMattingModeSelection") == "Soften Hairline":
                blurred = self._soft_blur(
                    swap_mask, max(self._feather(parameters) * 2, 3)
                )
                return torch.minimum(
                    swap_mask, torch.lerp(swap_mask, blurred, weight)
                ).clamp(0, 1)
            return (swap_mask * (1 - weight)).clamp(0, 1)
        except Exception as e:  # noqa: BLE001 -- optional pass must preserve earlier masks
            print(f"[WARN] Hair matting pass failed: {e}")
            return swap_mask
