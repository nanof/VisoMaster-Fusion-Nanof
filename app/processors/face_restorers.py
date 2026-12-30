import contextlib
import gc
import json
import math
import os
import threading
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch
import numpy as np
from torchvision.transforms import v2
from skimage import transform as trans
import kornia.geometry.transform as kgm

from app.processors.models_data import compound_models_mapping
from app.processors.step_times import timed
from app.processors.utils import faceutil

if TYPE_CHECKING:
    from app.processors.models_processor import ModelsProcessor


RESTORER_MODEL_MAP = {
    "GFPGAN-v1.4": "GFPGANv1.4",
    "GFPGAN-1024": "GFPGAN1024",
    "CodeFormer": "CodeFormer",
    "GPEN-256": "GPENBFR256",
    "GPEN-256 FP16 (HF)": "GPENBFR256FP16",
    "GPEN-256 Fast (128→256)": "GPENBFR256",
    "GPEN-256 Fast FP16 (128→256)": "GPENBFR256FP16",
    "GPEN-512": "GPENBFR512",
    "GPEN-1024": "GPENBFR1024",
    "GPEN-2048": "GPENBFR2048",
    "RestoreFormer++": "RestoreFormerPlusPlus",
    "RestoreFormer": "RestoreFormerFP16",
    "VQFR-v2": "VQFRv2",
    "DMDNet": "DMDNetTorch",
    "DMDNet FP16": "DMDNetTorch",
    "OSDFace": "OSDFace",
}


# Arguments of ``_get_gpen_runner`` for each GPEN restorer.
_GPEN_RUNNER_KEYS = {
    "GPEN-256": (256, "std"),
    "GPEN-256 FP16 (HF)": (256, "fp16hf"),
    "GPEN-256 Fast (128→256)": (256, "std"),
    "GPEN-256 Fast FP16 (128→256)": (256, "fp16hf"),
    "GPEN-512": (512, "std"),
    "GPEN-1024": (1024, "std"),
    "GPEN-2048": (2048, "std"),
}


class _CodeFormerDirectRunner:
    """Runs CodeFormerTorch without CUDA graph (same interface as CUDAGraphRunner)."""

    __slots__ = ("_model", "_fw")

    def __init__(self, model, fidelity_weight: float):
        self._model = model
        self._fw = float(fidelity_weight)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self._model(x, fidelity_weight=self._fw)


def _restorer_name(_restorers, _face, _det_type, restorer_type, *_, **__) -> str:
    return str(restorer_type)


def _batched_restorer_name(_restorers, _faces, restorer_type, *_, **__) -> str:
    return str(restorer_type)


class FaceRestorers:
    osdface_model_names = (
        "OSDFacePromptEncoder",
        "OSDFaceVAEEncoder",
        "OSDFaceUNet",
        "OSDFaceVAEDecoder",
    )

    def __init__(self, models_processor: "ModelsProcessor"):
        self.models_processor = models_processor
        self.active_model_slot1: Optional[str] = None
        self.active_model_slot2: Optional[str] = None
        self._warned_models: set[str] = set()  # To track warnings
        self._gfpgan_torch: Optional[object] = None  # GFPGANTorch (v1.4)
        self._gfpgan1024_torch: Optional[object] = None  # GFPGANTorch (1024)
        self._gfpgan_runner: Optional[object] = None  # CUDA graph runner (v1.4)
        self._gfpgan1024_runner: Optional[object] = None  # CUDA graph runner (1024)
        # Key (size, variant): variant "std" = GPEN-BFR-{size}.onnx; "fp16hf" = HF FP16 256 only.
        self._gpen_torch: Dict[Tuple[int, str], Optional[object]] = {}
        self._gpen_runner: Dict[Tuple[int, str], Optional[object]] = {}
        self._ref_ldm_encoder_torch: Optional[object] = None  # RefLDMEncoderTorch
        self._ref_ldm_encoder_runner: Optional[object] = None  # CUDA graph runner
        self._ref_ldm_decoder_torch: Optional[object] = None  # RefLDMDecoderTorch
        self._ref_ldm_decoder_runner: Optional[object] = None  # CUDA graph runner
        self._ref_ldm_unet_torch: Optional[object] = None  # RefLDMUNetTorch
        self._ref_ldm_unet_runner: dict = {}  # {use_exclusive: UNetCUDAGraphRunner}
        self._codeformer_torch: Optional[object] = None  # CodeFormerTorch
        self._codeformer_runner: Optional[object] = None  # CUDA graph runner
        self._codeformer_runner_w: Optional[float] = (
            None  # fidelity weight baked into runner
        )
        self._restoreformer_torch: Optional[object] = None  # RestoreFormerPlusPlusTorch
        self._restoreformer_runner: Optional[object] = None  # CUDA graph runner
        self._custom_inference_lock = threading.Lock()
        self._runner_locks: Dict[int, threading.Lock] = {}
        self._custom_init_lock = threading.Lock()  # serialises Custom-kernel lazy inits
        self._dmdnet_model: Optional[torch.nn.Module] = None
        self._dmdnet_lock = threading.Lock()
        self._restorer_ort_batch_session_disabled = False
        self._restorer_ort_batch_fail_logged = False
        self.model_map = dict(RESTORER_MODEL_MAP)
        self._active_extra_slots: dict[int, str] = {}
        self._slot_lock = threading.Lock()
        self._osdface_alphas_cumprod: Optional[list[float]] = None
        self._osdface_timestep: Optional[int] = None
        self._osdface_alpha: Optional[float] = None
        self._osdface_scratch: Dict[str, torch.Tensor] = {}

    def unload_dmdnet(self) -> None:
        with self._custom_init_lock:
            self._dmdnet_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def ensure_dmdnet_loaded(self) -> Optional[torch.nn.Module]:
        if self.models_processor.device != "cuda":
            if "DMDNetCuda" not in self._warned_models:
                print("[WARN] DMDNet is only supported on CUDA; skipping load.")
                self._warned_models.add("DMDNetCuda")
            return None
        with self._custom_init_lock:
            if self._dmdnet_model is not None:
                return self._dmdnet_model
            from pathlib import Path

            from app.processors.external.dmdnet_arch import DMDNet
            from app.processors.models_data import models_dir

            pth = Path(models_dir) / "pytorch_weights" / "DMDNet.pth"
            if not pth.is_file():
                if "DMDNetPath" not in self._warned_models:
                    print(
                        f"[WARN] DMDNet weights not found at {pth}. "
                        "Run download_models.py (includes pytorch_weights/DMDNet.pth)."
                    )
                    self._warned_models.add("DMDNetPath")
                return None
            try:
                net = DMDNet().to("cuda")
                state = torch.load(str(pth), map_location="cuda", weights_only=False)
                net.load_state_dict(state, strict=True)
                net.eval()
                self._dmdnet_model = net
                print("[INFO] DMDNet (PyTorch) loaded.")
                return net
            except Exception as e:
                print(f"[ERROR] Failed to load DMDNet: {e}")
                self._dmdnet_model = None
                return None

    def run_dmdnet(
        self,
        temp_nchw: torch.Tensor,
        lm68_xy: np.ndarray,
        output: torch.Tensor,
        sp_bchw_normalized: Optional[torch.Tensor] = None,
        sp_lm68_xy: Optional[np.ndarray] = None,
        use_half_autocast: bool = False,
    ) -> bool:
        """Run DMDNet on ``temp_nchw`` (B×3×512×512, normalized [-1,1]).

        Optional **specific** path: high-quality reference crop ``sp_bchw_normalized``
        with 68 landmarks ``sp_lm68_xy`` in the **same 512×512** space (runs ``memorize``
        then uses the specific branch in ``forward``). When omitted, uses generic memory only.

        ``use_half_autocast``: CUDA AMP (FP16) for ``memorize``/``forward``; weights stay FP32.
        Attention readout and AdaIN run in FP32 inside the model to avoid NaN/black ROI tiles.
        """
        model = self.ensure_dmdnet_loaded()
        if model is None:
            return False
        from app.processors.dmdnet_landmarks import get_component_location_tensor

        dev = next(model.parameters()).device
        dtype = torch.float32
        lq = temp_nchw.to(device=dev, dtype=dtype).contiguous()
        loc_t = (
            get_component_location_tensor(lm68_xy, dev)
            .unsqueeze(0)
            .to(device=dev, dtype=dtype)
        )

        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if use_half_autocast
            else contextlib.nullcontext()
        )

        sp_256 = sp_128 = sp_64 = None
        if sp_bchw_normalized is not None and sp_lm68_xy is not None:
            try:
                sp = sp_bchw_normalized.to(device=dev, dtype=dtype).contiguous()
                if sp.dim() != 4 or sp.shape[0] != 1 or sp.shape[1] != 3:
                    raise ValueError(f"expected sp (1,3,H,W), got {tuple(sp.shape)}")
                if sp.shape[2] != 512 or sp.shape[3] != 512:
                    sp = v2.functional.resize(sp, [512, 512], antialias=True)
                lm_sp = np.asarray(sp_lm68_xy, dtype=np.float32).reshape(68, 2)
                loc_sp = (
                    get_component_location_tensor(lm_sp, dev)
                    .unsqueeze(0)
                    .to(device=dev, dtype=dtype)
                )
                with torch.no_grad(), amp_ctx:
                    with self._dmdnet_lock, self.models_processor.torch_model_run():
                        sp_256, sp_128, sp_64 = model.memorize(sp, loc_sp)
            except Exception as e:
                if "DMDNetSpWarn" not in self._warned_models:
                    print(
                        f"[WARN] DMDNet specific-memory path failed ({e}); using generic memory only."
                    )
                    self._warned_models.add("DMDNetSpWarn")
                sp_256 = sp_128 = sp_64 = None

        try:
            with torch.no_grad(), amp_ctx:
                with self._dmdnet_lock, self.models_processor.torch_model_run():
                    ge, gs = model(
                        lq=lq,
                        loc=loc_t,
                        sp_256=sp_256,
                        sp_128=sp_128,
                        sp_64=sp_64,
                    )
            # Drop the unused head tensor immediately so peak VRAM does not hold both
            # GeOut and GSOut until this function returns (specific path = two full outputs).
            if gs is not None:
                output.copy_(gs.to(device=output.device, dtype=output.dtype))
                del ge, gs
            else:
                output.copy_(ge.to(device=output.device, dtype=output.dtype))
                del ge
            del lq, loc_t
            if sp_256 is not None:
                del sp_256, sp_128, sp_64
            return True
        except Exception as e:
            print(f"[ERROR] DMDNet forward failed: {e}")
            return False

    def is_model_used_by_extra_slots(self, model_name: str) -> bool:
        """True when the detailer (or another auxiliary slot) still needs this model."""
        canonical = self.model_map.get(model_name, model_name)
        window = getattr(self.models_processor, "main_window", None)
        control = getattr(window, "control", None) or {}
        if control.get("FaceDetailerEnableToggle", False) and self.model_map.get(
            control.get("FaceDetailerRestorerTypeSelection", "GPEN-1024"),
            control.get("FaceDetailerRestorerTypeSelection", "GPEN-1024"),
        ) == canonical:
            return True
        with self._slot_lock:
            return any(
                self.model_map.get(active, active) == canonical
                for active in self._active_extra_slots.values()
            )

    def _set_active_model(self, slot_id: int, restorer_type: str | None) -> None:
        """Record which restorer a slot owns, and release it when nothing else uses it."""
        stored = (
            None
            if restorer_type is None
            else self.model_map.get(restorer_type, restorer_type)
        )
        with self._slot_lock:
            if slot_id == 1:
                previous = self.active_model_slot1
                self.active_model_slot1 = stored
            elif slot_id == 2:
                previous = self.active_model_slot2
                self.active_model_slot2 = stored
            else:
                previous = self._active_extra_slots.pop(slot_id, None)
                if stored is not None:
                    self._active_extra_slots[slot_id] = stored
            active = [self.active_model_slot1, self.active_model_slot2]
            active.extend(self._active_extra_slots.values())
            previous_model = (
                self.model_map.get(previous, previous) if previous else None
            )
            still_used = any(
                (self.model_map.get(name, name) if name else None) == previous_model
                for name in active
            )

        if (
            previous_model
            and not still_used
            and not self.models_processor.is_model_active_in_ui(previous_model)
        ):
            self.models_processor.unload_model(previous_model)

    def release_extra_slot(self, slot_id: int) -> None:
        if slot_id < 3:
            raise ValueError("Only auxiliary restorer slots can be released here")
        self._set_active_model(slot_id, None)

    def unload_models(self):
        """Unloads the restorer models held in both slots and resets state."""
        if self.active_model_slot1:
            self.models_processor.unload_model(self.active_model_slot1)
            self.active_model_slot1 = None
        if self.active_model_slot2:
            self.models_processor.unload_model(self.active_model_slot2)
            self.active_model_slot2 = None
        with self._slot_lock:
            extra = list(self._active_extra_slots.values())
            self._active_extra_slots.clear()
        for model_name in extra:
            self.models_processor.unload_model(self.model_map.get(model_name, model_name))
        self.unload_dmdnet()
        self._unload_custom_torch_kernels()
        self._osdface_timestep = None
        self._osdface_alpha = None
        self._osdface_alphas_cumprod = None
        self._osdface_scratch.clear()

    def _unload_custom_torch_kernels(self) -> None:
        """Release Custom-provider PyTorch restorers (GPEN/GFPGAN/etc.) held outside ORT."""
        with self._custom_init_lock:
            self._gfpgan_torch = None
            self._gfpgan1024_torch = None
            self._gfpgan_runner = None
            self._gfpgan1024_runner = None
            self._gpen_torch.clear()
            self._gpen_runner.clear()
            self._ref_ldm_encoder_torch = None
            self._ref_ldm_encoder_runner = None
            self._ref_ldm_decoder_torch = None
            self._ref_ldm_decoder_runner = None
            self._ref_ldm_unet_torch = None
            self._ref_ldm_unet_runner.clear()
            self._codeformer_torch = None
            self._codeformer_runner = None
            self._codeformer_runner_w = None
            self._restoreformer_torch = None
            self._restoreformer_runner = None

    def _get_model_session(self, model_name: str):
        """
        Gets the model session by calling the centralized, provider-aware loader
        in ModelsProcessor. This ensures correct logging, caching, and provider handling.
        """
        # All complex logic is now delegated to the main loader.
        ort_session = self.models_processor.load_model(model_name)

        if not ort_session:
            if model_name not in self._warned_models:
                print(
                    f"[WARN] Model '{model_name}' failed to load or is not available. This operation will be skipped."
                )
                self._warned_models.add(model_name)
            return None
        return ort_session

    def _ort_output_dtype(self, model_name: str, output_name: str) -> torch.dtype:
        """Declared ONNX output dtype, or float32 if the session is unavailable."""
        if self.models_processor.get_onnx_session(model_name) is None:
            if self._get_model_session(model_name) is None:
                return torch.float32
        return self.models_processor.get_ort_io_torch_dtype(
            model_name, output_name, is_output=True
        )

    def _gfpgan_prefers_torch(self) -> bool:
        return self.models_processor.device == "cuda" and torch.cuda.is_available()

    def _gfpgan_output_dtype(self, is_1024: bool) -> torch.dtype:
        if self._gfpgan_prefers_torch():
            return torch.float32
        model_name = "GFPGAN1024" if is_1024 else "GFPGANv1.4"
        return self._ort_output_dtype(model_name, "output")

    def _gpen_output_dtype(self, model_name: str) -> torch.dtype:
        # Asking the ORT session would load it, and the custom kernel never uses it.
        if self._prefer_custom_gpen():
            return torch.float32
        return self._ort_output_dtype(model_name, "output")

    def _custom_runner_getter(self, restorer_type: str):
        """Function that builds the custom kernel of this restorer, or None."""
        if restorer_type in ("GFPGAN-v1.4", "GFPGAN-1024"):
            if self._gfpgan_prefers_torch():
                is_1024 = restorer_type == "GFPGAN-1024"
                return partial(self._get_gfpgan_runner, is_1024=is_1024)
        elif restorer_type in _GPEN_RUNNER_KEYS:
            if self._prefer_custom_gpen():
                return partial(self._get_gpen_runner, *_GPEN_RUNNER_KEYS[restorer_type])
        elif restorer_type == "CodeFormer":
            if self.models_processor.provider_name == "Custom":
                return self._get_codeformer_torch
        return None

    def is_restorer_ready(self, restorer_type: str) -> bool:
        """Whether a frame can use this restorer without waiting for a load."""
        if self._custom_runner_getter(restorer_type) is not None:
            if restorer_type == "GFPGAN-v1.4":
                return self._gfpgan_runner is not None
            if restorer_type == "GFPGAN-1024":
                return self._gfpgan1024_runner is not None
            if restorer_type == "CodeFormer":
                return self._codeformer_torch is not None
            return _GPEN_RUNNER_KEYS[restorer_type] in self._gpen_runner
        model_name = self.model_map.get(restorer_type)
        if model_name is None:
            return True
        if model_name == "DMDNetTorch":
            return self._dmdnet_model is not None
        mp = self.models_processor
        return all(
            mp.models.get(part) is not None or mp.models_trt.get(part) is not None
            for part in compound_models_mapping.get(model_name, (model_name,))
        )

    def prepare_restorer(self, restorer_type: str) -> None:
        """Load what the next frame needs to run this restorer."""
        build_runner = self._custom_runner_getter(restorer_type)
        if build_runner is not None and build_runner() is not None:
            return
        model_name = self.model_map.get(restorer_type)
        if model_name is not None:
            self.models_processor.load_model(model_name)

    def _get_gfpgan_runner(self, is_1024: bool = False):
        """Lazily load GFPGANTorch + CUDA graph runner (FP16 PyTorch kernel)."""
        model_attr = "_gfpgan1024_torch" if is_1024 else "_gfpgan_torch"
        runner_attr = "_gfpgan1024_runner" if is_1024 else "_gfpgan_runner"
        label = "GFPGAN-1024" if is_1024 else "GFPGAN v1.4"

        runner = getattr(self, runner_attr)
        if runner is not None:
            return runner
        self.models_processor.show_build_dialog.emit(
            "Loading face restorer",
            f"Compiling & capturing CUDA graph for {label}…\nFirst run only — future sessions load instantly from cache.",
        )
        try:
            with self._custom_init_lock:
                runner = getattr(self, runner_attr)
                if runner is not None:
                    return runner  # built by another thread while we waited
                model = getattr(self, model_attr)
                if model is None:
                    try:
                        import pathlib
                        from custom_kernels.gfpgan_v1_4.gfpgan_torch import GFPGANTorch

                        onnx_name = "gfpgan-1024.onnx" if is_1024 else "GFPGANv1.4.onnx"
                        onnx_path = str(
                            pathlib.Path(__file__).parent.parent.parent
                            / "model_assets"
                            / onnx_name
                        )
                        print(f"[GFPGANTorch] Loading PyTorch {label} model...")
                        m = GFPGANTorch.from_onnx(onnx_path).cuda().eval()
                        setattr(self, model_attr, m)
                        model = m
                    except Exception as e:
                        print(
                            f"[GFPGANTorch] Failed to load {label} custom kernel: {e}"
                        )
                        return None
                # Build CUDA graph runner
                try:
                    from custom_kernels.gfpgan_v1_4.gfpgan_torch import (
                        build_cuda_graph_runner,
                    )

                    with self.models_processor.cuda_graph_capture_lock:
                        # GFPGAN1024_TORCH_COMPILE=0 avoids its long first compilation.
                        skip_1024 = os.environ.get(
                            "GFPGAN1024_TORCH_COMPILE", ""
                        ).strip().lower() in ("0", "false", "no", "off")
                        use_compile = not (is_1024 and skip_1024)
                        r = build_cuda_graph_runner(
                            model,
                            inp_shape=(1, 3, 512, 512),
                            torch_compile=use_compile,
                        )
                    setattr(self, runner_attr, r)
                    runner = r
                except Exception as e:
                    print(
                        f"[GFPGANTorch] CUDA graph build failed for {label}, "
                        f"using direct inference: {e}"
                    )
                    setattr(self, runner_attr, model)
                    runner = model
        finally:
            self.models_processor.hide_build_dialog.emit()
        return runner

    def _get_gpen_runner(self, size: int, variant: str = "std"):
        """Lazily load GPENTorch + CUDA graph runner for GPEN-BFR-{size} (optional HF FP16 file)."""
        cache_key = (size, variant)
        if cache_key in self._gpen_runner:
            return self._gpen_runner.get(cache_key)
        label = f"{size}" + (" HF-FP16" if variant == "fp16hf" else "")
        _dlg_msg = (
            f"Loading GPEN-BFR-{label} (direct inference)…"
            if variant == "fp16hf"
            else f"Capturing CUDA graph for GPEN-BFR-{label}…"
        )
        self.models_processor.show_build_dialog.emit(
            "Finalizing Custom Provider",
            _dlg_msg,
        )
        try:
            with self._custom_init_lock:
                if cache_key in self._gpen_runner:
                    return self._gpen_runner.get(cache_key)
                model = self._gpen_torch.get(cache_key)
                if model is None:
                    try:
                        from custom_kernels.gpen_bfr.gpen_torch import GPENTorch
                        import pathlib

                        if size == 256 and variant == "fp16hf":
                            basename = "GPEN-BFR-256.fp16.onnx"
                        else:
                            basename = f"GPEN-BFR-{size}.onnx"
                        onnx_path = str(
                            pathlib.Path(__file__).parent.parent.parent
                            / "model_assets"
                            / basename
                        )
                        print(f"[GPENTorch] Loading {basename}…")
                        model = (
                            GPENTorch.from_onnx(onnx_path, compute_dtype=torch.float16)
                            .cuda()
                            .eval()
                        )
                        self._gpen_torch[cache_key] = model
                    except Exception as e:
                        print(f"[GPENTorch] Failed to load GPEN-BFR-{label}: {e}")
                        self._gpen_torch[cache_key] = None
                        self._gpen_runner[cache_key] = None
                        return None
                # FP16 HF weights: CUDA graph capture has been observed to hang or freeze
                # the app on some Windows + driver stacks; direct GPENTorch.__call__ is stable.
                if variant == "fp16hf":
                    print(
                        "[GPENTorch] FP16 HF: direct inference (CUDA graph capture skipped)."
                    )
                    self._gpen_runner[cache_key] = model
                else:
                    try:
                        from custom_kernels.gpen_bfr.gpen_torch import (
                            build_cuda_graph_runner,
                        )

                        inp_hw = model.in_size  # type: ignore[attr-defined]
                        with self.models_processor.cuda_graph_capture_lock:
                            runner = build_cuda_graph_runner(
                                model,  # type: ignore[arg-type]
                                inp_shape=(1, 3, inp_hw, inp_hw),
                            )
                        self._gpen_runner[cache_key] = runner
                    except Exception as e:
                        print(
                            f"[GPENTorch] CUDA graph build failed for GPEN-{label}, using direct inference: {e}"
                        )
                        self._gpen_runner[cache_key] = (
                            model  # fallback: direct model call
                        )
        finally:
            self.models_processor.hide_build_dialog.emit()
        return self._gpen_runner.get(cache_key)

    def _run_gfpgan_custom(
        self,
        image: torch.Tensor,
        output: torch.Tensor,
        *,
        is_1024: bool = False,
    ) -> bool:
        """Run GFPGAN via GFPGANTorch + CUDA graph (CUDA devices)."""
        runner = self._get_gfpgan_runner(is_1024=is_1024)
        if runner is None:
            return False
        with torch.no_grad():
            with self._custom_inference_lock, self.models_processor.torch_model_run():
                result = runner(image)
        output.copy_(result)
        return True

    def _prefer_custom_gpen(self) -> bool:
        """Whether GPEN should run via the custom torch CUDA-graph kernel.

        GPEN is in ``ONNX_MODELS_SKIP_TENSORRT_EP`` — TensorRT cannot run its graph,
        so under any GPU provider ORT falls back to the **CUDA EP**, which leaks
        ~0.5-1GB of intermediate activations on EVERY inference (confirmed via
        VRAM tracing) until the device OOMs; only destroying the session reclaims it.
        The custom torch CUDA-graph kernel is leak-free (torch-managed, reused
        memory) and faster, so prefer it on CUDA. Set VISIOMASTER_GPEN_FORCE_ORT=1
        to force the legacy (leaky) ORT path.
        """
        if self.models_processor.provider_name == "Custom":
            return True
        if os.environ.get("VISIOMASTER_GPEN_FORCE_ORT", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            return False
        return self.models_processor.device == "cuda" and torch.cuda.is_available()

    def _run_gpen_custom(
        self,
        size: int,
        image: torch.Tensor,
        output: torch.Tensor,
        variant: str = "std",
    ):
        """Run GPEN via Custom provider (GPENTorch + CUDA graph)."""
        runner = self._get_gpen_runner(size, variant)
        if runner is None:
            return False
        with torch.no_grad():
            with self._custom_inference_lock, self.models_processor.torch_model_run():
                result = runner(image)
        output.copy_(result)
        return True

    def _get_ref_ldm_encoder_runner(self):
        """Lazily load RefLDMEncoderTorch + CUDA graph runner."""
        if self._ref_ldm_encoder_runner is not None:
            return self._ref_ldm_encoder_runner
        self.models_processor.show_build_dialog.emit(
            "Finalizing Custom Provider",
            "Compiling & capturing CUDA graph for RefLDM VAE Encoder…\nFirst run only — future sessions load instantly from cache.",
        )
        try:
            with self._custom_init_lock:
                if self._ref_ldm_encoder_runner is not None:
                    return self._ref_ldm_encoder_runner
                if self._ref_ldm_encoder_torch is None:
                    try:
                        import pathlib
                        from custom_kernels.ref_ldm.ref_ldm_torch import (
                            RefLDMEncoderTorch,
                        )

                        onnx_path = str(
                            pathlib.Path(__file__).parent.parent.parent
                            / "model_assets"
                            / "ref_ldm_vae_encoder.onnx"
                        )
                        print("[RefLDMTorch] Loading VAE encoder...")
                        m = RefLDMEncoderTorch.from_onnx(onnx_path).cuda().eval()
                        self._ref_ldm_encoder_torch = m
                    except Exception as e:
                        print(f"[RefLDMTorch] Failed to load VAE encoder: {e}")
                        return None
                try:
                    from custom_kernels.ref_ldm.ref_ldm_torch import (
                        build_cuda_graph_runner,
                    )

                    with self.models_processor.cuda_graph_capture_lock:
                        runner = build_cuda_graph_runner(
                            self._ref_ldm_encoder_torch,
                            inp_shape=(1, 3, 512, 512),
                            torch_compile=True,
                        )
                    self._ref_ldm_encoder_runner = runner
                except Exception as e:
                    print(
                        f"[RefLDMTorch] CUDA graph build failed for encoder, using direct inference: {e}"
                    )
                    self._ref_ldm_encoder_runner = self._ref_ldm_encoder_torch
        finally:
            self.models_processor.hide_build_dialog.emit()
        return self._ref_ldm_encoder_runner

    def _get_ref_ldm_decoder_runner(self):
        """Lazily load RefLDMDecoderTorch + CUDA graph runner."""
        if self._ref_ldm_decoder_runner is not None:
            return self._ref_ldm_decoder_runner
        self.models_processor.show_build_dialog.emit(
            "Finalizing Custom Provider",
            "Compiling & capturing CUDA graph for RefLDM VAE Decoder…\nFirst run only — future sessions load instantly from cache.",
        )
        try:
            with self._custom_init_lock:
                if self._ref_ldm_decoder_runner is not None:
                    return self._ref_ldm_decoder_runner
                if self._ref_ldm_decoder_torch is None:
                    try:
                        import pathlib
                        from custom_kernels.ref_ldm.ref_ldm_torch import (
                            RefLDMDecoderTorch,
                        )

                        onnx_path = str(
                            pathlib.Path(__file__).parent.parent.parent
                            / "model_assets"
                            / "ref_ldm_vae_decoder.onnx"
                        )
                        print("[RefLDMTorch] Loading VAE decoder...")
                        m = RefLDMDecoderTorch.from_onnx(onnx_path).cuda().eval()
                        self._ref_ldm_decoder_torch = m
                    except Exception as e:
                        print(f"[RefLDMTorch] Failed to load VAE decoder: {e}")
                        return None
                try:
                    from custom_kernels.ref_ldm.ref_ldm_torch import (
                        build_cuda_graph_runner,
                    )

                    with self.models_processor.cuda_graph_capture_lock:
                        runner = build_cuda_graph_runner(
                            self._ref_ldm_decoder_torch,
                            inp_shape=(1, 8, 64, 64),
                            torch_compile=True,
                        )
                    self._ref_ldm_decoder_runner = runner
                except Exception as e:
                    print(
                        f"[RefLDMTorch] CUDA graph build failed for decoder, using direct inference: {e}"
                    )
                    self._ref_ldm_decoder_runner = self._ref_ldm_decoder_torch
        finally:
            self.models_processor.hide_build_dialog.emit()
        return self._ref_ldm_decoder_runner

    def _get_ref_ldm_unet_torch(self):
        """Lazily load RefLDMUNetTorch."""
        if self._ref_ldm_unet_torch is not None:
            return self._ref_ldm_unet_torch
        with self._custom_init_lock:
            if self._ref_ldm_unet_torch is None:
                try:
                    import pathlib
                    from custom_kernels.ref_ldm.ref_ldm_torch import RefLDMUNetTorch

                    onnx_path = str(
                        pathlib.Path(__file__).parent.parent.parent
                        / "model_assets"
                        / "ref_ldm_unet_external_kv.onnx"
                    )
                    print("[RefLDMTorch] Loading UNet...")
                    m = RefLDMUNetTorch.from_onnx(onnx_path).cuda().eval()
                    self._ref_ldm_unet_torch = m
                except Exception as e:
                    print(f"[RefLDMTorch] Failed to load UNet: {e}")
        return self._ref_ldm_unet_torch

    def _get_restoreformer_runner(self):
        """Lazily load RestoreFormerPlusPlusTorch + CUDA graph runner."""
        if self._restoreformer_runner is not None:
            return self._restoreformer_runner
        self.models_processor.show_build_dialog.emit(
            "Finalizing Custom Provider",
            "Compiling & capturing CUDA graph for RestoreFormer++…\nFirst run only — future sessions load instantly from cache.",
        )
        try:
            with self._custom_init_lock:
                if self._restoreformer_runner is not None:
                    return self._restoreformer_runner
                if self._restoreformer_torch is None:
                    try:
                        import pathlib
                        from custom_kernels.restoreformer.restoreformer_torch import (
                            RestoreFormerPlusPlusTorch,
                        )

                        onnx_path = str(
                            pathlib.Path(__file__).parent.parent.parent
                            / "model_assets"
                            / "RestoreFormerPlusPlus.fp16.onnx"
                        )
                        print("[RFP++Torch] Loading RestoreFormerPlusPlus model...")
                        m = (
                            RestoreFormerPlusPlusTorch.from_onnx(onnx_path)
                            .to(self.models_processor.get_effective_torch_device())
                            .eval()
                        )
                        self._restoreformer_torch = m
                    except Exception as e:
                        print(f"[RFP++Torch] Failed to load model: {e}")
                        return None
                try:
                    from custom_kernels.restoreformer.restoreformer_torch import (
                        build_cuda_graph_runner,
                    )

                    with self.models_processor.cuda_graph_capture_lock:
                        runner = build_cuda_graph_runner(
                            self._restoreformer_torch,
                            inp_shape=(1, 3, 512, 512),
                            torch_compile=True,
                        )
                    self._restoreformer_runner = runner
                except Exception as e:
                    print(
                        f"[RFP++Torch] CUDA graph build failed, using direct inference: {e}"
                    )
                    self._restoreformer_runner = self._restoreformer_torch
        finally:
            self.models_processor.hide_build_dialog.emit()
        return self._restoreformer_runner

    def _get_codeformer_torch(self):
        """Lazily load CodeFormerTorch (FP16 PyTorch kernel)."""
        if self._codeformer_torch is not None:
            return self._codeformer_torch
        self.models_processor.show_build_dialog.emit(
            "Finalizing Custom Provider",
            "Loading CodeFormer model (Custom provider)…\nThis only happens once.",
        )
        try:
            with self._custom_init_lock:
                if self._codeformer_torch is not None:
                    return self._codeformer_torch
                try:
                    import pathlib
                    from custom_kernels.codeformer.codeformer_torch import (
                        CodeFormerTorch,
                    )

                    onnx_path = str(
                        pathlib.Path(__file__).parent.parent.parent
                        / "model_assets"
                        / "codeformer_fp16.onnx"
                    )
                    self._codeformer_torch = (
                        CodeFormerTorch.from_onnx(onnx_path)
                        .to(self.models_processor.get_effective_torch_device())
                        .eval()
                    )
                except Exception as e:
                    print(f"[Custom] CodeFormerTorch load failed: {e}")
        finally:
            self.models_processor.hide_build_dialog.emit()
        return self._codeformer_torch

    def _get_codeformer_runner(self, model, fidelity_weight: float):
        """
        Return a CUDA-graph runner for the given fidelity_weight.

        The fidelity weight is baked into the graph at capture time.
        If the weight changes, the old runner is invalidated and a new one is
        built on the next call (one direct-inference frame in between).
        """
        w = round(float(fidelity_weight), 3)  # quantise to 3dp to reduce rebuilds
        if (
            self._codeformer_runner is not None
            and self._codeformer_runner_w is not None
            and abs(self._codeformer_runner_w - w) < 0.005
        ):
            return self._codeformer_runner

        # Invalidate stale runner — caller will use direct inference this frame.
        self._codeformer_runner = None
        self._codeformer_runner_w = None

        self.models_processor.show_build_dialog.emit(
            "Finalizing Custom Provider",
            f"Compiling & capturing CUDA graph for CodeFormer (w={w:.2f})…\nFirst run only — future sessions load instantly from cache.",
        )
        try:
            with self._custom_init_lock:
                # Re-check under lock in case another thread just built it.
                if (
                    self._codeformer_runner is not None
                    and self._codeformer_runner_w is not None
                    and abs(self._codeformer_runner_w - w) < 0.005
                ):
                    return self._codeformer_runner
                try:
                    from custom_kernels.codeformer.codeformer_torch import (
                        build_cuda_graph_runner,
                    )

                    with self.models_processor.cuda_graph_capture_lock:
                        # FP16 + Triton + CUDA graph (Tier 3). torch.compile (Tier 6) is
                        # skipped: Inductor subprocess often fails on Windows; it only
                        # added ~15% speed when it worked and blocked first-run for minutes.
                        runner = build_cuda_graph_runner(
                            model,
                            inp_shape=(1, 3, 512, 512),
                            fidelity_weight=w,
                            torch_compile=False,
                        )
                    self._codeformer_runner = runner
                    self._codeformer_runner_w = w
                except Exception as e:
                    print(f"[Custom] CodeFormer CUDA graph build failed: {e}")
                    self._codeformer_runner = _CodeFormerDirectRunner(model, w)
                    self._codeformer_runner_w = w
        finally:
            self.models_processor.hide_build_dialog.emit()
        return self._codeformer_runner

    def _run_model_with_lazy_build_check(
        self, model_name: str, ort_session, io_binding
    ):
        """
        Runs the ONNX session with IOBinding, handling TensorRT lazy build dialogs.
        This centralizes the try/finally logic for showing/hiding the build progress dialog
        and synchronizes CUDA before inference so PyTorch-prepared input buffers are
        visible to ORT. Set ``VISIOMASTER_ORT_IOBINDING_POST_SYNC=1`` to restore the
        old post-sync if needed.

        Args:
            model_name (str): The name of the model being run.
            ort_session: The ONNX Runtime session instance.
            io_binding: The pre-configured IOBinding object.

        Returns:
            list: The network outputs from copy_outputs_to_cpu().
        """
        is_lazy_build = self.models_processor.check_and_clear_pending_build(model_name)
        if is_lazy_build:
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
            )

        net_outs: list = []
        try:
            if self.models_processor.uses_cuda_ep_for_thread():
                torch.cuda.current_stream().synchronize()
            elif self.models_processor.device != "cpu":
                self.models_processor.syncvec.cpu()

            self.models_processor.run_session_with_iobinding(ort_session, io_binding)

            if os.environ.get(
                "VISIOMASTER_ORT_IOBINDING_POST_SYNC", ""
            ).strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            ):
                if self.models_processor.uses_cuda_ep_for_thread():
                    torch.cuda.current_stream().synchronize()
                elif self.models_processor.device != "cpu":
                    self.models_processor.syncvec.cpu()

            net_outs = io_binding.copy_outputs_to_cpu()

        finally:
            if is_lazy_build:
                self.models_processor.hide_build_dialog.emit()

        return net_outs

    @timed(_restorer_name)
    @torch.inference_mode()
    def apply_facerestorer(
        self,
        swapped_face_upscaled,
        restorer_det_type,
        restorer_type,
        restorer_blend,
        fidelity_weight,
        detect_score,
        target_kps=None,
        slot_id: int = 1,
        dmd_landmarks_68_crop: Optional[np.ndarray] = None,
        osdface_timestep: int = 399,
        osdface_latent_strength: float = 1.0,
        blend_dst: Optional[np.ndarray] = None,
    ):
        model_name_to_load = self.model_map.get(restorer_type)
        if not model_name_to_load:
            return swapped_face_upscaled

        # Slot 3 belongs to the detailer; never evict a model owned by another slot.
        self._set_active_model(slot_id, restorer_type)

        if (
            restorer_type in ("DMDNet", "DMDNet FP16")
            and self.models_processor.device != "cuda"
        ):
            return swapped_face_upscaled

        # If using a separate detection mode
        if restorer_det_type in ["Blend", "Reference"]:
            if restorer_det_type == "Blend":
                # Landmarks of the swap crop: the template the swapper was aligned
                # to when known, else the plain arcface128 one.
                if blend_dst is not None and np.shape(blend_dst) == (5, 2):
                    dst = np.asarray(blend_dst, dtype=np.float32)
                else:
                    dst = self.models_processor.arcface_dst * 4.0
                    dst[:, 0] += 32.0

            elif restorer_det_type == "Reference":
                # Instead of re-detecting landmarks, use the target_kps passed to the function.
                if target_kps is None or len(target_kps) == 0:
                    print(
                        "[WARN] 'Reference' alignment selected, but no target landmarks (target_kps) were provided. Skipping restoration."
                    )
                    return swapped_face_upscaled
                dst = target_kps

            try:
                # Use from_estimate constructor instead of .estimate()
                if hasattr(trans.SimilarityTransform, "from_estimate"):
                    tform = trans.SimilarityTransform.from_estimate(
                        dst, self.models_processor.FFHQ_kps
                    )
                else:
                    tform = trans.SimilarityTransform()
                    tform.estimate(dst, self.models_processor.FFHQ_kps)
            except Exception:
                return swapped_face_upscaled

            # OPTIMIZED: Direct GPU Affine Warp with Kornia, skipping torchvision crop/affine
            M_tensor = (
                torch.from_numpy(tform.params[0:2])
                .float()
                .unsqueeze(0)
                .to(swapped_face_upscaled.device)
            )
            img_b = (
                swapped_face_upscaled.unsqueeze(0)
                if swapped_face_upscaled.dim() == 3
                else swapped_face_upscaled
            )

            # Kornia allocates a new tensor here, so we own this memory space.
            # Border padding: the restorer must not see black strips where the
            # 512 FFHQ crop reaches past the swap crop.
            temp = kgm.warp_affine(
                img_b.float(),
                M_tensor,
                dsize=(512, 512),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).squeeze(0)
            # Safe to perform math operations since 'temp' is a brand new tensor
            temp = temp.float() / 255.0

        else:
            # If we did not warp the image, we MUST clone the original tensor
            # before applying division. Using .div_(255.0) on the original reference corrupts
            # memory for other threads (Race Condition).
            temp = swapped_face_upscaled.clone().float() / 255.0

        # Now safe to use inplace normalization as we definitely own the 'temp' memory footprint
        temp = v2.functional.normalize(
            temp, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True
        )

        if restorer_type in (
            "GPEN-256 Fast (128→256)",
            "GPEN-256 Fast FP16 (128→256)",
        ):
            # Low-res bottleneck before the fixed 256×256 GPEN ONNX (preview / small-face path).
            temp = v2.functional.resize(temp, [128, 128], antialias=True)
            temp = v2.functional.resize(temp, [256, 256], antialias=True)
        elif restorer_type in ("GPEN-256", "GPEN-256 FP16 (HF)"):
            temp = v2.functional.resize(temp, [256, 256], antialias=False)
        elif restorer_type == "OSDFace" and (temp.shape[-2], temp.shape[-1]) != (
            512,
            512,
        ):
            temp = v2.functional.resize(
                temp,
                [512, 512],
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=False,
            )
            temp.clamp_(-1.0, 1.0)

        temp = torch.unsqueeze(temp, 0).contiguous()

        # Bindings
        # FR-ROBUST-04: removed default 512x512 pre-allocation; each branch allocates at correct size
        outpred = None

        dev = self.models_processor.get_effective_torch_device()

        if restorer_type == "GFPGAN-v1.4":
            outpred = torch.empty(
                (1, 3, 512, 512),
                dtype=self._gfpgan_output_dtype(is_1024=False),
                device=dev,
            ).contiguous()
            if self.run_GFPGAN(temp, outpred) is False:
                return swapped_face_upscaled

        elif restorer_type == "GFPGAN-1024":
            outpred = torch.empty(
                (1, 3, 1024, 1024),
                dtype=self._gfpgan_output_dtype(is_1024=True),
                device=dev,
            ).contiguous()
            if self.run_GFPGAN1024(temp, outpred) is False:
                return swapped_face_upscaled

        elif restorer_type == "CodeFormer":
            outpred = torch.empty(
                (1, 3, 512, 512),
                dtype=self._ort_output_dtype("CodeFormer", "y"),
                device=dev,
            ).contiguous()
            if self.run_codeformer(temp, outpred, fidelity_weight) is False:
                return swapped_face_upscaled

        elif restorer_type == "GPEN-256":
            outpred = torch.empty(
                (1, 3, 256, 256),
                dtype=self._gpen_output_dtype("GPENBFR256"),
                device=dev,
            ).contiguous()
            if self.run_GPEN_256(temp, outpred) is False:
                return swapped_face_upscaled

        elif restorer_type == "GPEN-256 FP16 (HF)":
            outpred = torch.empty(
                (1, 3, 256, 256),
                dtype=self._gpen_output_dtype("GPENBFR256FP16"),
                device=dev,
            ).contiguous()
            if (
                self.run_GPEN_256(
                    temp, outpred, model_name="GPENBFR256FP16", gpen_variant="fp16hf"
                )
                is False
            ):
                return swapped_face_upscaled

        elif restorer_type == "GPEN-256 Fast (128→256)":
            outpred = torch.empty(
                (1, 3, 256, 256),
                dtype=self._gpen_output_dtype("GPENBFR256"),
                device=dev,
            ).contiguous()
            if self.run_GPEN_256(temp, outpred) is False:
                return swapped_face_upscaled

        elif restorer_type == "GPEN-256 Fast FP16 (128→256)":
            outpred = torch.empty(
                (1, 3, 256, 256),
                dtype=self._gpen_output_dtype("GPENBFR256FP16"),
                device=dev,
            ).contiguous()
            if (
                self.run_GPEN_256(
                    temp, outpred, model_name="GPENBFR256FP16", gpen_variant="fp16hf"
                )
                is False
            ):
                return swapped_face_upscaled

        elif restorer_type == "GPEN-512":
            outpred = torch.empty(
                (1, 3, 512, 512),
                dtype=self._gpen_output_dtype("GPENBFR512"),
                device=dev,
            ).contiguous()
            if self.run_GPEN_512(temp, outpred) is False:
                return swapped_face_upscaled

        elif restorer_type == "GPEN-1024":
            temp = v2.functional.resize(temp, [1024, 1024], antialias=False)
            outpred = torch.empty(
                (1, 3, 1024, 1024),
                dtype=self._gpen_output_dtype("GPENBFR1024"),
                device=dev,
            ).contiguous()
            if self.run_GPEN_1024(temp, outpred) is False:
                return swapped_face_upscaled

        elif restorer_type == "GPEN-2048":
            temp = v2.functional.resize(temp, [2048, 2048], antialias=False)
            outpred = torch.empty(
                (1, 3, 2048, 2048),
                dtype=self._gpen_output_dtype("GPENBFR2048"),
                device=dev,
            ).contiguous()
            if self.run_GPEN_2048(temp, outpred) is False:
                return swapped_face_upscaled

        elif restorer_type == "RestoreFormer++":
            outpred = torch.empty(
                (1, 3, 512, 512),
                dtype=self._ort_output_dtype("RestoreFormerPlusPlus", "2359"),
                device=dev,
            ).contiguous()
            if self.run_RestoreFormerPlusPlus(temp, outpred) is False:
                return swapped_face_upscaled

        elif restorer_type == "RestoreFormer":
            outpred = torch.empty(
                (1, 3, 512, 512),
                dtype=self._ort_output_dtype("RestoreFormerFP16", "output"),
                device=dev,
            ).contiguous()
            if self.run_RestoreFormer(temp, outpred) is False:
                return swapped_face_upscaled

        elif restorer_type == "VQFR-v2":
            outpred = torch.empty(
                (1, 3, 512, 512),
                dtype=self._ort_output_dtype("VQFRv2", "main_dec"),
                device=dev,
            ).contiguous()
            if self.run_VQFR_v2(temp, outpred, fidelity_weight) is False:
                return swapped_face_upscaled

        elif restorer_type in ("DMDNet", "DMDNet FP16"):
            outpred = torch.empty(
                (1, 3, 512, 512),
                dtype=torch.float32,
                device=dev,
            ).contiguous()
            if (
                dmd_landmarks_68_crop is None
                or np.asarray(dmd_landmarks_68_crop).size < 136
            ):
                if "DMDNetLm" not in self._warned_models:
                    print(
                        "[WARN] DMDNet: need target landmarks (106-point mode recommended). "
                        "Skipping restoration for this face."
                    )
                    self._warned_models.add("DMDNetLm")
                return swapped_face_upscaled
            lm68 = np.asarray(dmd_landmarks_68_crop, dtype=np.float32).reshape(68, 2)
            if restorer_det_type in ("Blend", "Reference"):
                lm68 = np.array(tform(lm68), dtype=np.float32)
            _dmd_amp = restorer_type == "DMDNet FP16"
            if not self.run_dmdnet(temp, lm68, outpred, use_half_autocast=_dmd_amp):
                return swapped_face_upscaled

        elif restorer_type == "OSDFace":
            outpred = torch.empty(
                (1, 3, 512, 512),
                dtype=torch.float32,
                device=dev,
            ).contiguous()
            success = self.run_OSDFace(
                temp,
                outpred,
                timestep_value=osdface_timestep,
                latent_strength=osdface_latent_strength,
            )
            if not success:
                return swapped_face_upscaled

        if outpred is None:
            return swapped_face_upscaled

        # Post-ONNX path (warp/resize) expects float32 activations.
        outpred = outpred.float()

        # OPTIMIZED: Fused in-place math operations to save VRAM allocations.
        # Math: ((x clamped [-1, 1]) + 1.0) * 127.5 is equivalent to /2 * 255.
        outpred = outpred.squeeze(0).clamp_(-1.0, 1.0).add_(1.0).mul_(127.5)

        if restorer_type in [
            "GPEN-256",
            "GPEN-256 FP16 (HF)",
            "GPEN-256 Fast (128→256)",
            "GPEN-256 Fast FP16 (128→256)",
            "GPEN-1024",
            "GPEN-2048",
            "GFPGAN-1024",
        ]:
            outpred = v2.functional.resize(outpred, [512, 512], antialias=True)

        # Invert Transform
        if restorer_det_type in ["Blend", "Reference"]:
            # OPTIMIZED: Direct Inverse GPU Affine Warp with Kornia
            M_inv_tensor = (
                torch.from_numpy(tform.inverse.params[0:2])
                .float()
                .unsqueeze(0)
                .to(outpred.device)
            )
            out_b = outpred.unsqueeze(0) if outpred.dim() == 3 else outpred
            dsize = (swapped_face_upscaled.shape[1], swapped_face_upscaled.shape[2])

            outpred = kgm.warp_affine(
                out_b,
                M_inv_tensor,
                dsize=(dsize[0], dsize[1]),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).squeeze(0)

            # Outside the restored FFHQ box keep the original swap, with a feathered
            # seam: zero padding used to leave a black strip at the crop bottom.
            valid_mask = faceutil.build_feathered_warp_valid_mask(
                int(out_b.shape[-2]),
                int(out_b.shape[-1]),
                M_inv_tensor,
                (dsize[0], dsize[1]),
                inset=2,
                feather=8,
            )
            orig_f = swapped_face_upscaled.to(
                device=outpred.device, dtype=outpred.dtype, non_blocking=True
            )
            outpred = torch.lerp(orig_f, outpred, valid_mask)
            del valid_mask, orig_f

        elif restorer_type == "OSDFace" and (outpred.shape[-2], outpred.shape[-1]) != (
            swapped_face_upscaled.shape[-2],
            swapped_face_upscaled.shape[-1],
        ):
            outpred = v2.functional.resize(
                outpred,
                [swapped_face_upscaled.shape[-2], swapped_face_upscaled.shape[-1]],
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=True,
            )

        # Blend (Disabled by default as in original code)
        # alpha = float(restorer_blend)/100.0
        # outpred = torch.add(torch.mul(outpred, alpha), torch.mul(swapped_face_upscaled, 1-alpha))

        return outpred

    def _ensure_osdface_scheduler_loaded(self) -> Optional[list[float]]:
        """Loads and caches the static alphas_cumprod schedule to prevent disk I/O during playback."""
        if self._osdface_alphas_cumprod is not None:
            return self._osdface_alphas_cumprod

        scheduler_path = self.models_processor.models_path.get("OSDFaceScheduler")
        if not scheduler_path:
            if "OSDFaceScheduler" not in self._warned_models:
                print("[WARN] OSDFace scheduler metadata path is not registered.")
                self._warned_models.add("OSDFaceScheduler")
            return None

        sched_file = Path(scheduler_path)
        if not sched_file.is_file():
            if "OSDFaceScheduler" not in self._warned_models:
                print(
                    f"[WARN] OSDFace scheduler metadata file not found at: {scheduler_path}"
                )
                self._warned_models.add("OSDFaceScheduler")
            return None

        try:
            scheduler_data = json.loads(sched_file.read_text(encoding="utf-8"))
            alphas_cumprod = scheduler_data.get("alphas_cumprod")
            if not isinstance(alphas_cumprod, list) or len(alphas_cumprod) == 0:
                print(
                    "[WARN] OSDFace scheduler metadata contains an invalid 'alphas_cumprod' schedule."
                )
                return None
            self._osdface_alphas_cumprod = [float(a) for a in alphas_cumprod]
            return self._osdface_alphas_cumprod
        except Exception as exc:
            print(f"[WARN] Failed to read OSDFace scheduler metadata: {exc}")
            return None

    def _get_osdface_alpha(self, timestep_value: int) -> Optional[Tuple[int, float]]:
        """Returns the bounded timestep index and precomputed alpha from memory."""
        if (
            self._osdface_timestep is not None
            and self._osdface_alpha is not None
            and self._osdface_timestep == timestep_value
        ):
            return self._osdface_timestep, self._osdface_alpha

        alphas_cumprod = self._ensure_osdface_scheduler_loaded()
        if alphas_cumprod is None:
            return None

        timestep = max(0, min(int(timestep_value), len(alphas_cumprod) - 1))
        alpha = alphas_cumprod[timestep]
        self._osdface_timestep = timestep
        self._osdface_alpha = alpha
        return timestep, alpha

    def _osdface_scratch_tensor(
        self,
        key: str,
        shape: tuple,
        dtype: torch.dtype,
        device,
    ) -> torch.Tensor:
        t = self._osdface_scratch.get(key)
        if (
            t is None
            or t.device != device
            or t.dtype != dtype
            or tuple(t.shape) != tuple(shape)
        ):
            t = torch.empty(shape, dtype=dtype, device=device).contiguous()
            self._osdface_scratch[key] = t
        return t

    def _run_osdface_ort(self, model_name: str, ort_session, io_binding) -> None:
        """ORT IOBinding for OSDFace without copying outputs back to CPU.

        Stages already bind GPU tensors; ``copy_outputs_to_cpu`` would add a
        host round-trip (the VAE decoder alone is a 512² RGB buffer) on every
        face without changing the bound device buffers.
        """
        is_lazy_build = self.models_processor.check_and_clear_pending_build(model_name)
        if is_lazy_build:
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
            )
        try:
            if self.models_processor.uses_cuda_ep_for_thread():
                torch.cuda.current_stream().synchronize()
            elif self.models_processor.device != "cpu":
                self.models_processor.syncvec.cpu()
            self.models_processor.run_session_with_iobinding(ort_session, io_binding)
        finally:
            if is_lazy_build:
                self.models_processor.hide_build_dialog.emit()

    @torch.no_grad()
    def run_OSDFace(
        self,
        image: torch.Tensor,
        output: torch.Tensor,
        timestep_value: int = 399,
        latent_strength: float = 1.0,
    ) -> bool:
        """One-step diffusion face restoration. Returns False if models/metadata are missing."""
        scheduler_state = self._get_osdface_alpha(int(timestep_value))
        if scheduler_state is None:
            return False
        timestep_idx, alpha_value = scheduler_state
        latent_strength_clamped = max(0.0, min(float(latent_strength), 1.0))
        mp = self.models_processor

        prompt_input = image.mul(0.5).add(0.5).clamp_(0.0, 1.0).contiguous()

        prompt_session = self._get_model_session("OSDFacePromptEncoder")
        if prompt_session is None:
            return False
        prompt_embeds = self._osdface_scratch_tensor(
            "prompt_embeds",
            (1, 77, 1024),
            mp.get_ort_io_torch_dtype(
                "OSDFacePromptEncoder",
                "prompt_embeds",
                is_output=True,
                session=prompt_session,
            ),
            image.device,
        )
        io_binding_prompt = prompt_session.io_binding()
        prompt_input = mp.bind_ort_io_input(
            io_binding_prompt,
            "OSDFacePromptEncoder",
            "lq_0_1",
            prompt_input,
            session=prompt_session,
        )
        mp.bind_ort_io_output(
            io_binding_prompt,
            "OSDFacePromptEncoder",
            "prompt_embeds",
            prompt_embeds,
            session=prompt_session,
        )
        self._run_osdface_ort(
            "OSDFacePromptEncoder", prompt_session, io_binding_prompt
        )

        vae_encoder_session = self._get_model_session("OSDFaceVAEEncoder")
        if vae_encoder_session is None:
            return False
        latent = self._osdface_scratch_tensor(
            "latent",
            (1, 4, 64, 64),
            mp.get_ort_io_torch_dtype(
                "OSDFaceVAEEncoder",
                "latent",
                is_output=True,
                session=vae_encoder_session,
            ),
            image.device,
        )
        io_binding_enc = vae_encoder_session.io_binding()
        image = mp.bind_ort_io_input(
            io_binding_enc,
            "OSDFaceVAEEncoder",
            "lq_neg1_1",
            image,
            session=vae_encoder_session,
        )
        mp.bind_ort_io_output(
            io_binding_enc,
            "OSDFaceVAEEncoder",
            "latent",
            latent,
            session=vae_encoder_session,
        )
        self._run_osdface_ort("OSDFaceVAEEncoder", vae_encoder_session, io_binding_enc)

        unet_session = self._get_model_session("OSDFaceUNet")
        if unet_session is None:
            return False
        noise_pred = self._osdface_scratch_tensor(
            "noise_pred",
            tuple(latent.shape),
            mp.get_ort_io_torch_dtype(
                "OSDFaceUNet",
                "noise_pred",
                is_output=True,
                session=unet_session,
            ),
            image.device,
        )
        timestep_tensor = self._osdface_scratch_tensor(
            "timestep",
            (1,),
            torch.int64,
            image.device,
        )
        timestep_tensor.fill_(int(timestep_idx))
        io_binding_unet = unet_session.io_binding()
        latent = mp.bind_ort_io_input(
            io_binding_unet,
            "OSDFaceUNet",
            "latent",
            latent,
            session=unet_session,
        )
        timestep_tensor = mp.bind_ort_io_input(
            io_binding_unet,
            "OSDFaceUNet",
            "timestep",
            timestep_tensor,
            session=unet_session,
        )
        prompt_embeds = mp.bind_ort_io_input(
            io_binding_unet,
            "OSDFaceUNet",
            "prompt_embeds",
            prompt_embeds,
            session=unet_session,
        )
        mp.bind_ort_io_output(
            io_binding_unet,
            "OSDFaceUNet",
            "noise_pred",
            noise_pred,
            session=unet_session,
        )
        self._run_osdface_ort("OSDFaceUNet", unet_session, io_binding_unet)

        sqrt_beta = math.sqrt(max(0.0, 1.0 - alpha_value))
        sqrt_alpha = math.sqrt(max(1e-8, alpha_value))
        x0_latent = torch.add(latent, noise_pred, alpha=-sqrt_beta).div_(sqrt_alpha)

        if latent_strength_clamped < 1.0:
            x0_latent = torch.lerp(
                latent, x0_latent, latent_strength_clamped
            ).contiguous()

        vae_decoder_session = self._get_model_session("OSDFaceVAEDecoder")
        if vae_decoder_session is None:
            return False
        decoded = self._osdface_scratch_tensor(
            "decoded",
            (1, 3, 512, 512),
            mp.get_ort_io_torch_dtype(
                "OSDFaceVAEDecoder",
                "image_0_1",
                is_output=True,
                session=vae_decoder_session,
            ),
            image.device,
        )
        io_binding_dec = vae_decoder_session.io_binding()
        x0_latent = mp.bind_ort_io_input(
            io_binding_dec,
            "OSDFaceVAEDecoder",
            "x0_latent",
            x0_latent,
            session=vae_decoder_session,
        )
        mp.bind_ort_io_output(
            io_binding_dec,
            "OSDFaceVAEDecoder",
            "image_0_1",
            decoded,
            session=vae_decoder_session,
        )
        self._run_osdface_ort("OSDFaceVAEDecoder", vae_decoder_session, io_binding_dec)

        output.copy_(decoded.float()).mul_(2.0).sub_(1.0)
        return True

    def run_vae_encoder(
        self, image_input_tensor: torch.Tensor, output_latent_tensor: torch.Tensor
    ):
        """
        Runs the VAE encoder model.
        image_input_tensor: Batch x 3 x Height x Width, float32, normalized to [-1, 1]
        output_latent_tensor: Placeholder for Batch x 8 x LatentH x LatentW, float32
        """
        model_name = "RefLDMVAEEncoder"
        # FR-BUG-04: use .get() to avoid KeyError when model is not yet loaded
        ort_session = self.models_processor.get_onnx_session(model_name)
        if ort_session is None:
            # Lazy reload in case clear_gpu_memory() cleared the session after a provider switch.
            self.models_processor.ensure_denoiser_models_loaded()
            ort_session = self.models_processor.get_onnx_session(model_name)
        if ort_session is None:
            error_msg = f"[ERROR] VAE Encoder model '{model_name}' not loaded when run_vae_encoder was called. This model should be loaded by ModelsProcessor.ensure_denoiser_models_loaded()."
            print(error_msg)
            raise RuntimeError(error_msg)

        input_name = (
            ort_session.get_inputs()[0].name
            if ort_session.get_inputs()
            else "image_input"
        )
        output_name = (
            ort_session.get_outputs()[0].name
            if ort_session.get_outputs()
            else "latent_pre_quant_unscaled"
        )

        io_binding = ort_session.io_binding()
        image_input_tensor = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            input_name,
            image_input_tensor,
            session=ort_session,
        )
        self.models_processor.bind_ort_io_output(
            io_binding,
            model_name,
            output_name,
            output_latent_tensor,
            session=ort_session,
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)

    def run_vae_decoder(
        self, latent_input_tensor: torch.Tensor, output_image_tensor: torch.Tensor
    ):
        """
        Runs the VAE decoder model.
        latent_input_tensor: Batch x 8 x LatentH x LatentW, float32
        output_image_tensor: Placeholder for Batch x 3 x H x W, float32, normalized to [-1, 1]
        """
        model_name = "RefLDMVAEDecoder"
        # FR-BUG-04: use .get() to avoid KeyError when model is not yet loaded
        ort_session = self.models_processor.get_onnx_session(model_name)
        if ort_session is None:
            # Lazy reload in case clear_gpu_memory() cleared the session after a provider switch.
            self.models_processor.ensure_denoiser_models_loaded()
            ort_session = self.models_processor.get_onnx_session(model_name)
        if ort_session is None:
            error_msg = f"[ERROR] VAE Decoder model '{model_name}' not loaded when run_vae_decoder was called. This model should be loaded by ModelsProcessor.ensure_denoiser_models_loaded()."
            print(error_msg)
            raise RuntimeError(error_msg)

        input_name = (
            ort_session.get_inputs()[0].name
            if ort_session.get_inputs()
            else "scaled_latent_input"
        )
        output_name = (
            ort_session.get_outputs()[0].name
            if ort_session.get_outputs()
            else "image_output"
        )

        io_binding = ort_session.io_binding()
        latent_input_tensor = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            input_name,
            latent_input_tensor,
            session=ort_session,
        )
        self.models_processor.bind_ort_io_output(
            io_binding,
            model_name,
            output_name,
            output_image_tensor,
            session=ort_session,
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)

    def run_ref_ldm_unet(
        self,
        x_noisy_plus_lq_latent: torch.Tensor,
        timesteps_tensor: torch.Tensor,
        is_ref_flag_tensor: torch.Tensor,
        use_reference_exclusive_path_globally_tensor: torch.Tensor,
        kv_tensor_map: Optional[Dict[str, Dict[str, torch.Tensor]]],
        output_unet_tensor: torch.Tensor,
    ):
        """
        Runs the UNet denoiser model with external K/V inputs.
        """
        model_name = self.models_processor.main_window.fixed_unet_model_name
        ort_session = self.models_processor.get_onnx_session(model_name)

        if not ort_session:
            # Enhanced error reporting
            error_messages = [
                f"[ERROR] UNet model '{model_name}' not loaded when run_ref_ldm_unet was called.",
                "  This model should be loaded by ModelsProcessor.apply_denoiser_unet or a similar setup routine.",
            ]
            print("\n".join(error_messages))
            return

        onnx_output_name = "unet_output"

        io_binding = ort_session.io_binding()
        bind_device_type = self.models_processor.get_ort_bind_device_type()
        bind_device_id = self.models_processor.get_ort_bind_input_cuda_device_id()

        x_noisy_plus_lq_latent = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            "x_noisy_plus_lq_latent",
            x_noisy_plus_lq_latent,
            device_type=bind_device_type,
            device_id=bind_device_id,
            session=ort_session,
        )
        timesteps_tensor = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            "timesteps",
            timesteps_tensor,
            device_type=bind_device_type,
            device_id=bind_device_id,
            session=ort_session,
        )
        is_ref_flag_tensor = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            "is_ref_flag_input",
            is_ref_flag_tensor,
            device_type=bind_device_type,
            device_id=bind_device_id,
            session=ort_session,
        )
        use_reference_exclusive_path_globally_tensor = (
            self.models_processor.bind_ort_io_input(
                io_binding,
                model_name,
                "use_reference_exclusive_path_globally_input",
                use_reference_exclusive_path_globally_tensor,
                device_type=bind_device_type,
                device_id=bind_device_id,
                session=ort_session,
            )
        )

        onnx_model_inputs = ort_session.get_inputs()
        onnx_kv_input_names_to_shape: Dict[str, tuple] = {
            inp.name: tuple(
                dim if isinstance(dim, int) and dim > 0 else 1 for dim in inp.shape
            )
            for inp in onnx_model_inputs
            if inp.name.endswith("_k_ext") or inp.name.endswith("_v_ext")
        }

        actual_kv_tensors_for_binding: Dict[str, torch.Tensor] = {}
        if kv_tensor_map:
            for pt_module_name, kv_pair in kv_tensor_map.items():
                onnx_base_name = pt_module_name.replace(".", "_")
                k_name_onnx = f"{onnx_base_name}_k_ext"
                v_name_onnx = f"{onnx_base_name}_v_ext"

                k_tensor_original = kv_pair.get("k")
                v_tensor_original = kv_pair.get("v")

                if (
                    k_tensor_original is not None
                    and k_name_onnx in onnx_kv_input_names_to_shape
                ):
                    td_k = self.models_processor.get_ort_io_torch_dtype(
                        model_name,
                        k_name_onnx,
                        is_output=False,
                        session=ort_session,
                    )
                    actual_kv_tensors_for_binding[k_name_onnx] = (
                        k_tensor_original.unsqueeze(0)
                        .to(
                            device=self.models_processor.get_effective_torch_device(),
                            dtype=td_k,
                        )
                        .contiguous()
                    )

                if (
                    v_tensor_original is not None
                    and v_name_onnx in onnx_kv_input_names_to_shape
                ):
                    td_v = self.models_processor.get_ort_io_torch_dtype(
                        model_name,
                        v_name_onnx,
                        is_output=False,
                        session=ort_session,
                    )
                    actual_kv_tensors_for_binding[v_name_onnx] = (
                        v_tensor_original.unsqueeze(0)
                        .to(
                            device=self.models_processor.get_effective_torch_device(),
                            dtype=td_v,
                        )
                        .contiguous()
                    )

        # IMPORTANT: Keep references to temporary zero tensors to prevent GC
        keep_alive_tensors: list = []
        # FS-MEM-01: also keep actual KV tensors alive to prevent premature GC
        keep_alive_tensors.extend(actual_kv_tensors_for_binding.values())

        for onnx_kv_name, expected_shape in onnx_kv_input_names_to_shape.items():
            tensor_to_bind = actual_kv_tensors_for_binding.get(onnx_kv_name)

            if tensor_to_bind is None:
                td_z = self.models_processor.get_ort_io_torch_dtype(
                    model_name,
                    onnx_kv_name,
                    is_output=False,
                    session=ort_session,
                )
                tensor_to_bind = torch.zeros(
                    expected_shape,
                    dtype=td_z,
                    device=self.models_processor.get_effective_torch_device(),
                ).contiguous()
                # We MUST store this tensor in a list that persists for the function scope
                # Otherwise, it might be garbage collected before .run() is called
                keep_alive_tensors.append(tensor_to_bind)

            tensor_to_bind = self.models_processor.bind_ort_io_input(
                io_binding,
                model_name,
                onnx_kv_name,
                tensor_to_bind,
                device_type=bind_device_type,
                device_id=bind_device_id,
                session=ort_session,
            )

        self.models_processor.bind_ort_io_output(
            io_binding,
            model_name,
            onnx_output_name,
            output_unet_tensor,
            device_type=bind_device_type,
            device_id=bind_device_id,
            session=ort_session,
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)

    def restorer_ort_batched_attempt_enabled(self) -> bool:
        """PERF-008: mirror VISIOMASTER_INSWAPPER_ORT_BATCH semantics for restorer B>1."""
        if self.models_processor.provider_name == "Custom":
            return False
        if self._restorer_ort_batch_session_disabled:
            return False
        v_raw = os.environ.get("VISIOMASTER_RESTORER_ORT_BATCH", "").strip()
        vl = v_raw.lower()
        if vl in ("0", "false", "no", "off"):
            return False
        if self.models_processor.provider_name == "TensorRT-Engine":
            if vl not in ("1", "true", "yes", "on"):
                return False
        return True

    @timed(_batched_restorer_name)
    @torch.inference_mode()
    def try_apply_facerestorer_batched_original_stack(
        self,
        swaps_bchw_0_255: torch.Tensor,
        restorer_effective_type: str,
        fidelity_weight: float,
    ) -> torch.Tensor | None:
        """
        One ORT forward for B>=2 faces (``FaceRestorerDetTypeSelection`` == Original only).
        Input: ``(B,3,H,W)`` float in ~0..255; output same spatial size per row.
        """
        if not self.restorer_ort_batched_attempt_enabled():
            return None
        if swaps_bchw_0_255.dim() != 4 or swaps_bchw_0_255.shape[1] != 3:
            return None
        b = int(swaps_bchw_0_255.shape[0])
        if b < 2:
            return None
        if restorer_effective_type not in ("GFPGAN-v1.4", "CodeFormer"):
            return None
        dev = self.models_processor.get_effective_torch_device()
        x = swaps_bchw_0_255.to(device=dev, dtype=torch.float32).contiguous()
        _, _, h0, w0 = x.shape
        temp = (x / 255.0).clamp(0.0, 1.0)
        temp = v2.functional.normalize(
            temp, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=False
        )
        try:
            if restorer_effective_type == "GFPGAN-v1.4":
                mn = "GFPGANv1.4"
                if temp.shape[-2] != 512 or temp.shape[-1] != 512:
                    temp = v2.functional.resize(temp, [512, 512], antialias=True)
                outpred = torch.empty(
                    (b, 3, 512, 512),
                    dtype=self._ort_output_dtype(mn, "output"),
                    device=dev,
                ).contiguous()
                if self.run_GFPGAN(temp, outpred) is False:
                    return None
                out = outpred.float().clamp_(-1.0, 1.0).add_(1.0).mul_(127.5)
            else:
                mn = "CodeFormer"
                if temp.shape[-2] != 512 or temp.shape[-1] != 512:
                    temp = v2.functional.resize(temp, [512, 512], antialias=True)
                outpred = torch.empty(
                    (b, 3, 512, 512),
                    dtype=self._ort_output_dtype(mn, "y"),
                    device=dev,
                ).contiguous()
                self.run_codeformer(temp, outpred, float(fidelity_weight))
                out = outpred.float().clamp_(-1.0, 1.0).add_(1.0).mul_(127.5)
        except Exception as e:
            self._restorer_ort_batch_session_disabled = True
            if not self._restorer_ort_batch_fail_logged:
                self._restorer_ort_batch_fail_logged = True
                print(
                    f"[WARN] Batched face restorer ORT failed (B={b}); falling back per-face. "
                    f"First error: {e}. For TensorRT-Engine, set VISIOMASTER_RESTORER_ORT_BATCH=1 "
                    "only if the engine supports dynamic batch.",
                    flush=True,
                )
            return None
        if out.shape[-2] != h0 or out.shape[-1] != w0:
            out = v2.functional.resize(out, [h0, w0], antialias=True)
        return out.contiguous()

    def run_GFPGAN(self, image, output):
        if self._gfpgan_prefers_torch():
            if self._run_gfpgan_custom(image, output, is_1024=False):
                return True

        model_name = "GFPGANv1.4"

        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False

        io_binding = ort_session.io_binding()
        image = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            "input",
            image,
            session=ort_session,
        )
        self.models_processor.bind_ort_io_output(
            io_binding,
            model_name,
            "output",
            output,
            session=ort_session,
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)
        return True

    def run_GFPGAN1024(self, image, output):
        if self._gfpgan_prefers_torch():
            if self._run_gfpgan_custom(image, output, is_1024=True):
                return True

        model_name = "GFPGAN1024"

        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False

        io_binding = ort_session.io_binding()
        image = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            "input",
            image,
            session=ort_session,
        )
        self.models_processor.bind_ort_io_output(
            io_binding,
            model_name,
            "output",
            output,
            session=ort_session,
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)

    def run_GPEN_256(
        self,
        image,
        output,
        *,
        model_name: str = "GPENBFR256",
        gpen_variant: str = "std",
    ):
        if self._prefer_custom_gpen():
            if self._run_gpen_custom(256, image, output, variant=gpen_variant):
                return True

        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False

        io_binding = ort_session.io_binding()
        td_out = self.models_processor.get_ort_io_torch_dtype(
            model_name,
            "output",
            is_output=True,
            session=ort_session,
        )
        out_bind = (
            output
            if output.dtype == td_out
            else torch.empty(
                (1, 3, 256, 256), dtype=td_out, device=output.device
            ).contiguous()
        )
        image = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            "input",
            image,
            session=ort_session,
        )
        self.models_processor.bind_ort_io_output(
            io_binding,
            model_name,
            "output",
            out_bind,
            session=ort_session,
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)
        if out_bind is not output:
            output.copy_(out_bind.to(dtype=output.dtype))
        return True

    def run_GPEN_512(self, image, output):
        model_name = "GPENBFR512"

        if self._prefer_custom_gpen():
            if self._run_gpen_custom(512, image, output, variant="std"):
                return True

        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False

        io_binding = ort_session.io_binding()
        image = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            "input",
            image,
            session=ort_session,
        )
        self.models_processor.bind_ort_io_output(
            io_binding,
            model_name,
            "output",
            output,
            session=ort_session,
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)

    def run_GPEN_1024(self, image, output):
        model_name = "GPENBFR1024"

        if self._prefer_custom_gpen():
            if self._run_gpen_custom(1024, image, output, variant="std"):
                return True

        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False

        io_binding = ort_session.io_binding()
        image = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            "input",
            image,
            session=ort_session,
        )
        self.models_processor.bind_ort_io_output(
            io_binding,
            model_name,
            "output",
            output,
            session=ort_session,
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)

    def run_GPEN_2048(self, image, output):
        model_name = "GPENBFR2048"

        if self._prefer_custom_gpen():
            if self._run_gpen_custom(2048, image, output, variant="std"):
                return True

        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False

        io_binding = ort_session.io_binding()
        image = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            "input",
            image,
            session=ort_session,
        )
        self.models_processor.bind_ort_io_output(
            io_binding,
            model_name,
            "output",
            output,
            session=ort_session,
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)

    def run_codeformer(self, image, output, fidelity_weight_value=0.9):
        if self.models_processor.provider_name == "Custom":
            model = self._get_codeformer_torch()
            if model is not None:
                w = float(fidelity_weight_value)
                dev = next(model.parameters()).device
                image = image.to(device=dev, dtype=torch.float32).contiguous()
                runner = self._get_codeformer_runner(model, w)
                with torch.no_grad():
                    with (
                        self._get_runner_lock(model),
                        self.models_processor.torch_model_run(),
                    ):
                        try:
                            if runner is not None:
                                result = runner(image)
                            else:
                                result = model(image, fidelity_weight=w)
                        except Exception as e:
                            print(
                                f"[Custom] CodeFormer runner failed, using direct "
                                f"inference: {e}"
                            )
                            with self._custom_init_lock:
                                self._codeformer_runner = _CodeFormerDirectRunner(
                                    model, w
                                )
                                self._codeformer_runner_w = w
                            result = model(image, fidelity_weight=w)
                output.copy_(result)
                return True

        model_name = "CodeFormer"
        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False

        io_binding = ort_session.io_binding()
        image = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            "x",
            image,
            session=ort_session,
        )
        w = np.array([fidelity_weight_value], dtype=np.double)
        io_binding.bind_cpu_input("w", w)
        self.models_processor.bind_ort_io_output(
            io_binding,
            model_name,
            "y",
            output,
            session=ort_session,
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)

    def run_VQFR_v2(self, image, output, fidelity_ratio_value):
        model_name = "VQFRv2"
        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False

        # FR-ROBUST-05: replace assert with an explicit ValueError so it is never silenced by -O flag
        if not (0.0 <= fidelity_ratio_value <= 1.0):
            raise ValueError(
                f"fidelity_ratio_value must be in [0,1], got {fidelity_ratio_value}"
            )
        fidelity_ratio = torch.tensor(fidelity_ratio_value, dtype=torch.float32).to(
            self.models_processor.get_effective_torch_device()
        )

        io_binding = ort_session.io_binding()
        image = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            "x_lq",
            image,
            session=ort_session,
        )
        fidelity_ratio = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            "fidelity_ratio",
            fidelity_ratio,
            session=ort_session,
        )
        self.models_processor.bind_ort_output_dynamic(io_binding, "enc_feat")
        self.models_processor.bind_ort_output_dynamic(io_binding, "quant_logit")
        self.models_processor.bind_ort_output_dynamic(io_binding, "texture_dec")
        self.models_processor.bind_ort_io_output(
            io_binding,
            model_name,
            "main_dec",
            output,
            session=ort_session,
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)

    def run_RestoreFormer(self, image_fp32_nchw, output_fp32_nchw):
        """RestoreFormer base (FP16 ONNX): entrada/salida NCHW normalizada [-1,1]."""
        model_name = "RestoreFormerFP16"
        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False
        td_in = self.models_processor.get_ort_io_torch_dtype(
            model_name,
            "input",
            is_output=False,
            session=ort_session,
        )
        td_out = self.models_processor.get_ort_io_torch_dtype(
            model_name,
            "output",
            is_output=True,
            session=ort_session,
        )
        x_in = image_fp32_nchw.to(dtype=td_in).contiguous()
        out16 = torch.empty(
            (1, 3, 512, 512),
            dtype=td_out,
            device=self.models_processor.get_effective_torch_device(),
        ).contiguous()
        io_binding = ort_session.io_binding()
        x_in = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            "input",
            x_in,
            session=ort_session,
        )
        self.models_processor.bind_ort_io_output(
            io_binding,
            model_name,
            "output",
            out16,
            session=ort_session,
        )
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)
        output_fp32_nchw.copy_(out16.float())
        return True

    def run_RestoreFormerPlusPlus(self, image, output):
        model_name = "RestoreFormerPlusPlus"
        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False

        io_binding = ort_session.io_binding()
        image = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            "input",
            image,
            session=ort_session,
        )
        self.models_processor.bind_ort_io_output(
            io_binding,
            model_name,
            "2359",
            output,
            session=ort_session,
        )
        self.models_processor.bind_ort_output_dynamic(io_binding, "1228")
        self.models_processor.bind_ort_output_dynamic(io_binding, "1238")
        self.models_processor.bind_ort_output_dynamic(io_binding, "onnx::MatMul_1198")
        self.models_processor.bind_ort_output_dynamic(io_binding, "onnx::Shape_1184")
        self.models_processor.bind_ort_output_dynamic(io_binding, "onnx::ArgMin_1182")
        self.models_processor.bind_ort_output_dynamic(io_binding, "input.1")
        self.models_processor.bind_ort_output_dynamic(io_binding, "x")
        self.models_processor.bind_ort_output_dynamic(io_binding, "x.3")
        self.models_processor.bind_ort_output_dynamic(io_binding, "x.7")
        self.models_processor.bind_ort_output_dynamic(io_binding, "x.11")
        self.models_processor.bind_ort_output_dynamic(io_binding, "x.15")
        self.models_processor.bind_ort_output_dynamic(io_binding, "input.252")
        self.models_processor.bind_ort_output_dynamic(io_binding, "input.280")
        self.models_processor.bind_ort_output_dynamic(io_binding, "input.288")

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)
