import logging
from typing import TYPE_CHECKING, Any, Dict, Optional

import cv2
import torch
import threading
import numpy as np
from torchvision import transforms
from torchvision.transforms import v2
import torch.nn.functional as F

from app.processors.external.clipseg import CLIPDensePredT
from app.processors.models_data import models_dir
from app.processors.step_times import timed

if TYPE_CHECKING:
    from app.processors.models_processor import ModelsProcessor

_VGG_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_VGG_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

logger = logging.getLogger(__name__)

# Occluder and DFL XSeg can collapse on extreme profiles and zero the swap mask.
# Rescue only when BOTH an extreme angle and a collapsed face area are present:
# a low face ratio on a frontal face is also what a real hand/microphone looks like.
# yaw_deg is degrees away from the camera (5-landmark pseudo-degrees, or YawNet
# folded by yaw_from_frontal). 0 is frontal and ~90 is profile on both scales.
# These defaults are a plausible guess, NOT CALIBRATED against real footage.
# The safeguard is off unless the user turns it on.
_SEG_GUARD_MIN_ABS_YAW = 60.0
_SEG_GUARD_MIN_FACE_RATIO = 0.10
# Degrees over which the safeguard ramps up above _SEG_GUARD_MIN_ABS_YAW.
_SEG_GUARD_YAW_RAMP_DEG = 15.0


class FaceMasks:
    """
    Manages mask generation and manipulation for face swapping.
    Handles FaceParser, Occluder, XSeg, CLIP, and VGG-based differencing.
    """

    def __init__(self, models_processor: "ModelsProcessor"):
        self.models_processor = models_processor
        # Caches for morphological operations to avoid re-allocating tensors
        self._morph_kernels: Dict[tuple, torch.Tensor] = {}
        self._kernel_cache: Dict[str, torch.Tensor] = {}
        self._meshgrid_cache: Dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

        # --- Thread safety locks for caches and lazy loading ---
        self._morph_cache_lock = threading.Lock()
        self._kernel_cache_lock = threading.Lock()
        self._meshgrid_cache_lock = threading.Lock()
        self._clip_load_lock = threading.Lock()
        self._custom_inference_lock = threading.Lock()
        self._runner_locks: Dict[Any, threading.Lock] = {}
        self._faceparser_init_lock = threading.Lock()
        self._xseg_init_lock = threading.Lock()
        self._occluder_init_lock = threading.Lock()
        self._vgg_init_lock = threading.Lock()

        self.clip_model_loaded = False
        self.active_models: set[str] = set()

        self._faceparser_torch: Optional[object] = None
        self._faceparser_runner: Optional[object] = None
        self._xseg_torch: Optional[object] = None
        self._xseg_runner: Optional[object] = None
        self._occluder_torch: Optional[object] = None
        self._occluder_runner: Optional[object] = None
        self._vgg_combo_torch: Optional[object] = None
        self._vgg_combo_runner: Optional[object] = None

    def _get_runner_lock(self, runner):
        with self._custom_inference_lock:
            r_id = id(runner)
            if r_id not in self._runner_locks:
                self._runner_locks[r_id] = threading.Lock()
            return self._runner_locks[r_id]

    def unload_models(self):
        """Unloads all models managed by this class via the processor."""
        with self.models_processor.model_lock:
            for model_name in list(self.active_models):
                self.models_processor.unload_model(model_name)
            self.active_models.clear()
        with self._faceparser_init_lock:
            self._faceparser_torch = None
            self._faceparser_runner = None
        with self._xseg_init_lock:
            self._xseg_torch = None
            self._xseg_runner = None
        with self._occluder_init_lock:
            self._occluder_torch = None
            self._occluder_runner = None
        with self._vgg_init_lock:
            self._vgg_combo_torch = None
            self._vgg_combo_runner = None

    # --- Inference Helpers ---

    def _get_faceparser_runner(self):
        """Lazy-load the FaceParserResnet34Torch Custom-kernel runner."""
        if self._faceparser_runner is not None:
            return self._faceparser_runner
        self.models_processor.show_build_dialog.emit(
            "Finalizing Custom Provider",
            "Compiling & capturing CUDA graph for FaceParser…\nFirst run only — future sessions load instantly from cache.",
        )
        try:
            with self._faceparser_init_lock:
                if self._faceparser_runner is not None:
                    return self._faceparser_runner
                if self._faceparser_torch is None:
                    try:
                        import pathlib
                        from custom_kernels.faceparser_resnet34.faceparser_resnet34_torch import (
                            FaceParserResnet34Torch,
                        )

                        onnx_path = str(
                            pathlib.Path(__file__).parent.parent.parent
                            / "model_assets"
                            / "faceparser_resnet34.onnx"
                        )
                        m = (
                            FaceParserResnet34Torch.from_onnx(onnx_path)
                            .to(self.models_processor.get_effective_torch_device())
                            .eval()
                        )
                        self._faceparser_torch = m
                    except Exception as e:
                        print(f"[Custom] faceparser_resnet34 load failed: {e}")
                        return None
                try:
                    from custom_kernels.faceparser_resnet34.faceparser_resnet34_torch import (
                        build_cuda_graph_runner,
                    )

                    with self.models_processor.cuda_graph_capture_lock:
                        self._faceparser_runner = build_cuda_graph_runner(
                            self._faceparser_torch, torch_compile=True
                        )
                except Exception as e:
                    print(
                        f"[Custom] faceparser_resnet34 graph runner failed, using eager: {e}"
                    )
                    self._faceparser_runner = self._faceparser_torch
        finally:
            self.models_processor.hide_build_dialog.emit()
        return self._faceparser_runner

    def _get_xseg_runner(self):
        """Lazy-load the XSegTorch Custom-kernel runner."""
        if self._xseg_runner is not None:
            return self._xseg_runner
        self.models_processor.show_build_dialog.emit(
            "Finalizing Custom Provider",
            "Compiling & capturing CUDA graph for XSeg mask model…\nFirst run only — future sessions load instantly from cache.",
        )
        try:
            with self._xseg_init_lock:
                if self._xseg_runner is not None:
                    return self._xseg_runner
                if self._xseg_torch is None:
                    try:
                        import pathlib
                        from custom_kernels.xseg.xseg_torch import XSegTorch

                        onnx_path = str(
                            pathlib.Path(__file__).parent.parent.parent
                            / "model_assets"
                            / "XSeg_model.onnx"
                        )
                        m = (
                            XSegTorch.from_onnx(onnx_path)
                            .to(self.models_processor.get_effective_torch_device())
                            .eval()
                        )
                        self._xseg_torch = m
                    except Exception as e:
                        print(f"[Custom] xseg load failed: {e}")
                        return None
                try:
                    from custom_kernels.xseg.xseg_torch import build_cuda_graph_runner

                    with self.models_processor.cuda_graph_capture_lock:
                        self._xseg_runner = build_cuda_graph_runner(
                            self._xseg_torch, torch_compile=True
                        )
                except Exception as e:
                    print(f"[Custom] xseg graph runner failed, using eager: {e}")
                    self._xseg_runner = self._xseg_torch
        finally:
            self.models_processor.hide_build_dialog.emit()
        return self._xseg_runner

    def _get_occluder_runner(self):
        """Lazy-load the OccluderTorch Custom-kernel runner."""
        if self._occluder_runner is not None:
            return self._occluder_runner
        self.models_processor.show_build_dialog.emit(
            "Finalizing Custom Provider",
            "Compiling & capturing CUDA graph for Occluder mask model…\nFirst run only — future sessions load instantly from cache.",
        )
        try:
            with self._occluder_init_lock:
                if self._occluder_runner is not None:
                    return self._occluder_runner
                if self._occluder_torch is None:
                    try:
                        import pathlib
                        from custom_kernels.occluder.occluder_torch import OccluderTorch

                        onnx_path = str(
                            pathlib.Path(__file__).parent.parent.parent
                            / "model_assets"
                            / "occluder.onnx"
                        )
                        m = (
                            OccluderTorch.from_onnx(onnx_path)
                            .to(self.models_processor.get_effective_torch_device())
                            .eval()
                        )
                        self._occluder_torch = m
                    except Exception as e:
                        print(f"[Custom] occluder load failed: {e}")
                        return None
                try:
                    from custom_kernels.occluder.occluder_torch import (
                        build_cuda_graph_runner,
                    )

                    with self.models_processor.cuda_graph_capture_lock:
                        self._occluder_runner = build_cuda_graph_runner(
                            self._occluder_torch, torch_compile=True
                        )
                except Exception as e:
                    print(f"[Custom] occluder graph runner failed, using eager: {e}")
                    self._occluder_runner = self._occluder_torch
        finally:
            self.models_processor.hide_build_dialog.emit()
        return self._occluder_runner

    def _get_vgg_combo_runner(self):
        """Lazy-load the VggComboTorch Custom-kernel runner."""
        if self._vgg_combo_runner is not None:
            return self._vgg_combo_runner
        self.models_processor.show_build_dialog.emit(
            "Finalizing Custom Provider",
            "Compiling & capturing CUDA graph for VGG face differencing model…\nFirst run only — future sessions load instantly from cache.",
        )
        try:
            with self._vgg_init_lock:
                if self._vgg_combo_runner is not None:
                    return self._vgg_combo_runner
                if self._vgg_combo_torch is None:
                    try:
                        import pathlib
                        from custom_kernels.vgg_combo.vgg_combo_torch import (
                            VggComboTorch,
                        )

                        onnx_path = str(
                            pathlib.Path(__file__).parent.parent.parent
                            / "model_assets"
                            / "vgg_combo_relu3_3_relu3_1.onnx"
                        )
                        m = (
                            VggComboTorch.from_onnx(onnx_path)
                            .to(self.models_processor.get_effective_torch_device())
                            .eval()
                        )
                        self._vgg_combo_torch = m
                    except Exception as e:
                        print(f"[Custom] vgg_combo load failed: {e}")
                        return None
                try:
                    from custom_kernels.vgg_combo.vgg_combo_torch import (
                        build_cuda_graph_runner,
                    )

                    with self.models_processor.cuda_graph_capture_lock:
                        self._vgg_combo_runner = build_cuda_graph_runner(
                            self._vgg_combo_torch, torch_compile=True
                        )
                except Exception as e:
                    print(f"[Custom] vgg_combo CUDA graph failed, using eager: {e}")
                    self._vgg_combo_runner = self._vgg_combo_torch
        finally:
            self.models_processor.hide_build_dialog.emit()
        return self._vgg_combo_runner

    def _faceparser_labels(
        self,
        img_uint8_3x512x512: torch.Tensor,
        parameters: dict | None = None,
    ) -> torch.Tensor:
        """
        Runs FaceParser on a 512x512 input.
        Returns: NATIVE 512x512 label tensor (Long).
        """
        backbone = (parameters or {}).get("FaceParserBackboneSelection", "ResNet34")
        model_name = (
            "FaceParsingBiSeNet18" if backbone == "BiSeNet-18" else "FaceParser"
        )

        # Preprocessing: [0..255] -> [0..1] -> Normalize (shared by all paths)
        x = img_uint8_3x512x512.float().div(255.0)
        x = v2.functional.normalize(x, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        x = x.unsqueeze(0).contiguous()

        # Custom path: bypass ORT entirely
        if (
            model_name == "FaceParser"
            and self.models_processor.provider_name == "Custom"
        ):
            runner = self._get_faceparser_runner()
            if runner is not None:
                with torch.no_grad():
                    with (
                        self._get_runner_lock(runner),
                        self.models_processor.torch_model_run(),
                    ):
                        out = runner(x)
                        labels_512 = out.argmax(dim=1).squeeze(0).to(torch.long)
                        if self.models_processor.uses_cuda_ep_for_thread():
                            torch.cuda.current_stream().synchronize()
                return labels_512
            # Custom runner unavailable — fall through to ORT

        # ORT path
        ort_session = self.models_processor.get_onnx_session(model_name)
        if not ort_session:
            ort_session = self.models_processor.load_model(model_name)

        if not ort_session:
            # Fallback empty labels
            return torch.zeros(
                (512, 512), dtype=torch.long, device=img_uint8_3x512x512.device
            )

        # Binding I/O (use ModelsProcessor helpers — ORT expects device_type "cuda", not "cuda:0")
        in0 = ort_session.get_inputs()[0].name
        out_name = "output"
        td_out = self.models_processor.get_ort_io_torch_dtype(
            model_name,
            out_name,
            is_output=True,
            session=ort_session,
        )
        out = torch.empty(
            (1, 19, 512, 512),
            dtype=td_out,
            device=self.models_processor.get_effective_torch_device(),
        )
        io = ort_session.io_binding()
        x = self.models_processor.bind_ort_io_input(
            io, model_name, in0, x, session=ort_session
        )
        for ometa in ort_session.get_outputs():
            if ometa.name == out_name:
                self.models_processor.bind_ort_io_output(
                    io, model_name, out_name, out, session=ort_session
                )
            else:
                self.models_processor.bind_ort_output_dynamic(io, ometa.name)

        # Handle Lazy TensorRT Build
        is_lazy_build = self.models_processor.check_and_clear_pending_build(model_name)
        if is_lazy_build:
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
            )

        try:
            # PRE-INFERENCE SYNC: Ensure PyTorch memory is ready
            if self.models_processor.uses_cuda_ep_for_thread():
                torch.cuda.current_stream().synchronize()
            elif self.models_processor.device != "cpu":
                self.models_processor.syncvec.cpu()

            self.models_processor.run_session_with_iobinding(ort_session, io)

        finally:
            if is_lazy_build:
                self.models_processor.hide_build_dialog.emit()

        # Argmax to get class indices: (1, 19, 512, 512) -> (512, 512)
        labels_512 = out.argmax(dim=1).squeeze(0).to(torch.long)
        return labels_512

    def run_rvm_portrait_alpha(
        self, face_chw_float_rgb_0_255: torch.Tensor
    ) -> torch.Tensor:
        """
        RVM ONNX (mobilenetv3): devuelve alfa [1, H, W] float32 en el dispositivo activo.
        Estado recurrente en cero (calidad de vídeo completo requeriría estado entre frames).
        """
        model_name = "RvmPortraitMatting"
        dev = self.models_processor.get_effective_torch_device()
        H, W = (
            int(face_chw_float_rgb_0_255.shape[1]),
            int(face_chw_float_rgb_0_255.shape[2]),
        )
        src = (face_chw_float_rgb_0_255.float() / 255.0).clamp(0.0, 1.0)
        src = src.unsqueeze(0).contiguous()

        ort_session = self.models_processor.get_onnx_session(model_name)
        if ort_session is None:
            ort_session = self.models_processor.load_model(model_name)
        if ort_session is None:
            return torch.ones((1, H, W), dtype=torch.float32, device=dev)

        ins = {i.name: i for i in ort_session.get_inputs()}
        td_src = self.models_processor.get_ort_io_torch_dtype(
            model_name,
            ins["src"].name,
            is_output=False,
            session=ort_session,
        )
        td_r1 = self.models_processor.get_ort_io_torch_dtype(
            model_name,
            ins["r1i"].name,
            is_output=False,
            session=ort_session,
        )
        td_r2 = self.models_processor.get_ort_io_torch_dtype(
            model_name,
            ins["r2i"].name,
            is_output=False,
            session=ort_session,
        )
        td_r3 = self.models_processor.get_ort_io_torch_dtype(
            model_name,
            ins["r3i"].name,
            is_output=False,
            session=ort_session,
        )
        td_r4 = self.models_processor.get_ort_io_torch_dtype(
            model_name,
            ins["r4i"].name,
            is_output=False,
            session=ort_session,
        )
        td_dr = self.models_processor.get_ort_io_torch_dtype(
            model_name,
            ins["downsample_ratio"].name,
            is_output=False,
            session=ort_session,
        )
        td_pha = self.models_processor.get_ort_io_torch_dtype(
            model_name,
            "pha",
            is_output=True,
            session=ort_session,
        )

        src = src.to(dtype=td_src).contiguous()
        r1 = torch.zeros((1, 16, H // 4, W // 4), dtype=td_r1, device=dev)
        r2 = torch.zeros((1, 20, H // 8, W // 8), dtype=td_r2, device=dev)
        r3 = torch.zeros((1, 40, H // 16, W // 16), dtype=td_r3, device=dev)
        r4 = torch.zeros((1, 64, H // 32, W // 32), dtype=td_r4, device=dev)
        dr = torch.tensor([0.5], dtype=td_dr, device=dev).contiguous()
        pha = torch.empty((1, 1, H, W), dtype=td_pha, device=dev).contiguous()

        is_lazy = self.models_processor.check_and_clear_pending_build(model_name)
        if is_lazy:
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
            )
        try:
            if str(dev).startswith("cuda") and torch.cuda.is_available():
                io = ort_session.io_binding()
                dt = self.models_processor.get_ort_bind_device_type()
                cuda_id = self.models_processor.get_ort_bind_input_cuda_device_id()
                src = self.models_processor.bind_ort_io_input(
                    io,
                    model_name,
                    ins["src"].name,
                    src,
                    device_type=dt,
                    device_id=cuda_id,
                    session=ort_session,
                )
                r1 = self.models_processor.bind_ort_io_input(
                    io,
                    model_name,
                    ins["r1i"].name,
                    r1,
                    device_type=dt,
                    device_id=cuda_id,
                    session=ort_session,
                )
                r2 = self.models_processor.bind_ort_io_input(
                    io,
                    model_name,
                    ins["r2i"].name,
                    r2,
                    device_type=dt,
                    device_id=cuda_id,
                    session=ort_session,
                )
                r3 = self.models_processor.bind_ort_io_input(
                    io,
                    model_name,
                    ins["r3i"].name,
                    r3,
                    device_type=dt,
                    device_id=cuda_id,
                    session=ort_session,
                )
                r4 = self.models_processor.bind_ort_io_input(
                    io,
                    model_name,
                    ins["r4i"].name,
                    r4,
                    device_type=dt,
                    device_id=cuda_id,
                    session=ort_session,
                )
                dr = self.models_processor.bind_ort_io_input(
                    io,
                    model_name,
                    ins["downsample_ratio"].name,
                    dr,
                    device_type=dt,
                    device_id=cuda_id,
                    session=ort_session,
                )
                outs_meta = ort_session.get_outputs()
                for o in outs_meta:
                    if o.name != "pha":
                        self.models_processor.bind_ort_output_dynamic(io, o.name)
                self.models_processor.bind_ort_io_output(
                    io,
                    model_name,
                    "pha",
                    pha,
                    device_type=dt,
                    device_id=cuda_id,
                    session=ort_session,
                )
                torch.cuda.current_stream().synchronize()
                self.models_processor.run_session_with_iobinding(ort_session, io)
                torch.cuda.current_stream().synchronize()
            else:
                # PERF-003: CPU (or CPU-routed) ORT — IOBinding evita alloc NumPy por frame.
                dt = self.models_processor.get_ort_bind_device_type()
                cid = self.models_processor.get_ort_bind_input_cuda_device_id()
                bind_dev = torch.device("cpu") if dt == "cpu" else dev
                if isinstance(bind_dev, str):
                    bind_dev = torch.device(bind_dev)

                def _to_bind_dev(t: torch.Tensor) -> torch.Tensor:
                    tc = t.contiguous()
                    if tc.device != bind_dev:
                        return tc.to(bind_dev, non_blocking=False).contiguous()
                    return tc

                io = ort_session.io_binding()
                self.models_processor.bind_ort_io_input(
                    io,
                    model_name,
                    ins["src"].name,
                    _to_bind_dev(src),
                    device_type=dt,
                    device_id=cid,
                    session=ort_session,
                )
                self.models_processor.bind_ort_io_input(
                    io,
                    model_name,
                    ins["r1i"].name,
                    _to_bind_dev(r1),
                    device_type=dt,
                    device_id=cid,
                    session=ort_session,
                )
                self.models_processor.bind_ort_io_input(
                    io,
                    model_name,
                    ins["r2i"].name,
                    _to_bind_dev(r2),
                    device_type=dt,
                    device_id=cid,
                    session=ort_session,
                )
                self.models_processor.bind_ort_io_input(
                    io,
                    model_name,
                    ins["r3i"].name,
                    _to_bind_dev(r3),
                    device_type=dt,
                    device_id=cid,
                    session=ort_session,
                )
                self.models_processor.bind_ort_io_input(
                    io,
                    model_name,
                    ins["r4i"].name,
                    _to_bind_dev(r4),
                    device_type=dt,
                    device_id=cid,
                    session=ort_session,
                )
                self.models_processor.bind_ort_io_input(
                    io,
                    model_name,
                    ins["downsample_ratio"].name,
                    _to_bind_dev(dr),
                    device_type=dt,
                    device_id=cid,
                    session=ort_session,
                )
                pha_buf = torch.empty(
                    (1, 1, H, W), dtype=td_pha, device=bind_dev
                ).contiguous()
                outs_meta = ort_session.get_outputs()
                for o in outs_meta:
                    if o.name != "pha":
                        self.models_processor.bind_ort_output_dynamic(io, o.name)
                self.models_processor.bind_ort_io_output(
                    io,
                    model_name,
                    "pha",
                    pha_buf,
                    device_type=dt,
                    device_id=cid,
                    session=ort_session,
                )
                if self.models_processor.uses_cuda_ep_for_thread():
                    torch.cuda.current_stream().synchronize()
                elif self.models_processor.device != "cpu":
                    self.models_processor.syncvec.cpu()
                self.models_processor.run_session_with_iobinding(ort_session, io)
                pha = pha_buf.to(face_chw_float_rgb_0_255.device, non_blocking=False)
        finally:
            if is_lazy:
                self.models_processor.hide_build_dialog.emit()
        return pha.squeeze(0)

    def run_u2netp_salient_alpha(
        self, face_chw_float_rgb_0_255: torch.Tensor
    ) -> torch.Tensor:
        """u2netp (rembg): máscara saliente 1xHxW, entrada 320."""
        model_name = "U2NetpSalientSeg"
        dev = self.models_processor.get_effective_torch_device()
        H, W = (
            int(face_chw_float_rgb_0_255.shape[1]),
            int(face_chw_float_rgb_0_255.shape[2]),
        )
        x = (face_chw_float_rgb_0_255.float() / 255.0).clamp(0.0, 1.0)
        x = v2.functional.resize(x.unsqueeze(0), [320, 320], antialias=True)

        ort_session = self.models_processor.get_onnx_session(model_name)
        if ort_session is None:
            ort_session = self.models_processor.load_model(model_name)
        if ort_session is None:
            return torch.ones((1, H, W), dtype=torch.float32, device=dev)

        x = v2.functional.normalize(x, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        x = x.contiguous()
        in_name = ort_session.get_inputs()[0].name
        out_names = [o.name for o in ort_session.get_outputs()]
        last_name = out_names[-1]
        td_in = self.models_processor.get_ort_io_torch_dtype(
            model_name,
            in_name,
            is_output=False,
            session=ort_session,
        )
        td_last = self.models_processor.get_ort_io_torch_dtype(
            model_name,
            last_name,
            is_output=True,
            session=ort_session,
        )
        x = x.to(dtype=td_in).contiguous()

        if str(dev).startswith("cuda") and torch.cuda.is_available():
            io = ort_session.io_binding()
            dt = self.models_processor.get_ort_bind_device_type()
            cuda_id = self.models_processor.get_ort_bind_input_cuda_device_id()
            x = self.models_processor.bind_ort_io_input(
                io,
                model_name,
                in_name,
                x,
                device_type=dt,
                device_id=cuda_id,
                session=ort_session,
            )
            out_t = torch.empty(
                (1, 1, 320, 320), dtype=td_last, device=dev
            ).contiguous()
            for name in out_names:
                if name == last_name:
                    self.models_processor.bind_ort_io_output(
                        io,
                        model_name,
                        name,
                        out_t,
                        device_type=dt,
                        device_id=cuda_id,
                        session=ort_session,
                    )
                else:
                    self.models_processor.bind_ort_output_dynamic(io, name)
            is_lazy = self.models_processor.check_and_clear_pending_build(model_name)
            if is_lazy:
                self.models_processor.show_build_dialog.emit(
                    "Finalizing TensorRT Build",
                    f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
                )
            try:
                torch.cuda.current_stream().synchronize()
                self.models_processor.run_session_with_iobinding(ort_session, io)
                torch.cuda.current_stream().synchronize()
            finally:
                if is_lazy:
                    self.models_processor.hide_build_dialog.emit()
            prob = torch.sigmoid(out_t)
        else:
            dt = self.models_processor.get_ort_bind_device_type()
            cid = self.models_processor.get_ort_bind_input_cuda_device_id()
            bind_dev = torch.device("cpu") if dt == "cpu" else dev
            if isinstance(bind_dev, str):
                bind_dev = torch.device(bind_dev)
            xb = x.contiguous()
            if xb.device != bind_dev:
                xb = xb.to(bind_dev, non_blocking=False).contiguous()
            io = ort_session.io_binding()
            self.models_processor.bind_ort_io_input(
                io,
                model_name,
                in_name,
                xb,
                device_type=dt,
                device_id=cid,
                session=ort_session,
            )
            out_t = torch.empty(
                (1, 1, 320, 320), dtype=td_last, device=bind_dev
            ).contiguous()
            for name in out_names:
                if name == last_name:
                    self.models_processor.bind_ort_io_output(
                        io,
                        model_name,
                        name,
                        out_t,
                        device_type=dt,
                        device_id=cid,
                        session=ort_session,
                    )
                else:
                    self.models_processor.bind_ort_output_dynamic(io, name)
            if self.models_processor.uses_cuda_ep_for_thread():
                torch.cuda.current_stream().synchronize()
            elif self.models_processor.device != "cpu":
                self.models_processor.syncvec.cpu()
            self.models_processor.run_session_with_iobinding(ort_session, io)
            prob = torch.sigmoid(out_t.to(dev, non_blocking=False))

        prob = v2.functional.resize(prob, [H, W], antialias=True)
        return prob.squeeze(0)

    # --- Mouth Processing Logic ---

    def _enhance_and_align_swapped_mouth(
        self,
        swap_img: torch.Tensor,
        labels_swap: torch.Tensor,
        parameters: dict,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """
        Isolates the inner mouth from the raw swap, applies Thresholded Edge-Aware
        Unsharp Masking (USM) if requested, and applies the user's Zoom (Scale)
        using Center of Mass for stable anchoring.
        """
        # Group labels for performance
        mouth_swap = (labels_swap == 11) | (labels_swap == 12) | (labels_swap == 13)
        inner_swap = labels_swap == 11
        lips_swap = (labels_swap == 12) | (labels_swap == 13)

        if inner_swap.sum() == 0:
            return None, None

        # FM-16: guard against empty mouth_swap before calling max()/min() on it
        if mouth_swap.sum() == 0:
            return None, None

        enhanced_swap_img = swap_img.clone()

        # --- Thresholded Edge-Aware Unsharp Masking (USM) ---
        sharpen_amount = parameters.get("MouthParserStretchSharpenDecimalSlider", 0.0)

        if sharpen_amount > 0.0:
            y_ind, x_ind = torch.where(mouth_swap)
            # Add padding for processing
            ymin, ymax = (
                max(0, y_ind.min().item() - 15),
                min(swap_img.shape[1], y_ind.max().item() + 15),
            )
            xmin, xmax = (
                max(0, x_ind.min().item() - 15),
                min(swap_img.shape[2], x_ind.max().item() + 15),
            )

            mouth_crop = swap_img[:, ymin:ymax, xmin:xmax].clone().float()

            # 1. Apply Gaussian Blur to find the base frequencies
            blurred_mouth = v2.functional.gaussian_blur(
                mouth_crop, kernel_size=5, sigma=1.0
            )

            # 2. Subtract blurred image from original to isolate edges
            high_freq_edges = mouth_crop - blurred_mouth

            # Threshold to protect smooth skin/noise
            # Only amplify edges if their magnitude is above 5.0 (out of 255)
            threshold = 3.0
            mask_edges = (torch.abs(high_freq_edges) > threshold).float()

            # 3. Add the amplified edges back to the original image ONLY where threshold is met
            sharpened_mouth = mouth_crop + (
                sharpen_amount * high_freq_edges * mask_edges
            )

            sharpened_mouth = torch.clamp(sharpened_mouth, 0.0, 255.0).to(
                swap_img.dtype
            )
            enhanced_swap_img[:, ymin:ymax, xmin:xmax] = sharpened_mouth

        # --- Alignment Logic (Stable Center of Mass) ---
        y_s_full, x_s_full = torch.where(mouth_swap)
        y_s_inner, _ = torch.where(inner_swap)

        # Use Mean (Center of Mass) instead of min/max to avoid temporal jittering
        cx_s = x_s_full.float().mean()
        # Keep the top of the inner mouth as Y anchor (but average the top 5% to avoid 1-pixel noise)
        top_y_k = max(1, int(y_s_inner.shape[0] * 0.01))
        cy_s = torch.topk(y_s_inner.float(), k=top_y_k, largest=False).values.mean()

        mouthzoom = parameters.get("MouthParserStretchDecimalSlider", 1.05)

        # Affine transform parameters
        affine_kwargs = {
            "angle": 0.0,
            "translate": [0.0, 0.0],
            "scale": mouthzoom,
            "shear": [0.0, 0.0],
            "center": [cx_s.item(), cy_s.item()],
        }

        overlay = v2.functional.affine(
            enhanced_swap_img,
            interpolation=v2.InterpolationMode.BILINEAR,
            **affine_kwargs,
        )

        inner_swap_transformed = v2.functional.affine(
            inner_swap.unsqueeze(0).float(),
            interpolation=v2.InterpolationMode.NEAREST,
            **affine_kwargs,
        ).squeeze(0)

        lips_swap_transformed = v2.functional.affine(
            lips_swap.unsqueeze(0).float(),
            interpolation=v2.InterpolationMode.NEAREST,
            **affine_kwargs,
        ).squeeze(0)

        lips_swap_transformed = self._dilate_binary(
            lips_swap_transformed, 1, mode="conv"
        )

        # Combine masks
        overlay_mask = inner_swap.float()
        overlay_mask = overlay_mask * (1.0 - lips_swap_transformed)
        overlay_mask = torch.minimum(overlay_mask, inner_swap_transformed)
        overlay_mask = self._dilate_binary(overlay_mask, 1, mode="conv")

        # Dynamic blur size based on mouth width to prevent harsh seams
        mouth_width = x_s_full.max() - x_s_full.min()
        dynamic_kernel = (
            int(mouth_width.item() * 0.15) | 1
        )  # 15% of width, force odd number
        dynamic_kernel = max(5, min(31, dynamic_kernel))  # Clamp between 5 and 31

        overlay_mask = v2.functional.gaussian_blur(
            overlay_mask.unsqueeze(0),
            kernel_size=dynamic_kernel,
            sigma=dynamic_kernel / 3.0,
        ).squeeze(0)

        # Multiply by inner_swap to prevent blur from bleeding onto the lips
        final_mask = overlay_mask * inner_swap.float()

        return overlay, final_mask

    @staticmethod
    def _mouth_vertical_anchors(
        labels_orig: torch.Tensor,
        labels_swap: torch.Tensor,
        inner_orig: torch.Tensor,
        inner_swap: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Heights that must match in both faces: the lower edge of the upper lip, so the
        teeth hang from it. The top of the opening depends on what the parser takes for
        teeth, and is only used when one of the faces shows no upper lip.
        """
        uppers = (labels_orig == 12, labels_swap == 12)
        if bool(uppers[0].any() & uppers[1].any()):
            lips = [torch.where(upper)[0].float() for upper in uppers]
            return tuple(y.mean() + 1.5 * y.std(correction=0) for y in lips)
        tops = [torch.where(inner)[0].float() for inner in (inner_orig, inner_swap)]
        return tuple(
            torch.topk(y, k=max(1, int(y.shape[0] * 0.01)), largest=False).values.mean()
            for y in tops
        )

    def _enhance_and_align_original_mouth(
        self,
        img_orig: torch.Tensor,
        img_swap: torch.Tensor,
        labels_orig: torch.Tensor,
        labels_swap: torch.Tensor,
        parameters: dict,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """
        Creates an aligned mouth overlay from the original image to the swap image.
        Strictly limited to the INNER mouth (class 11) to avoid overriding swapped lips.
        """
        inner_orig = labels_orig == 11
        inner_swap = labels_swap == 11

        # We strictly require the inner mouth.
        # If the mouth is closed, we cannot restore original teeth/tongue.
        if inner_orig.sum() == 0 or inner_swap.sum() == 0:
            return None, None

        mouth_orig = (labels_orig == 11) | (labels_orig == 12) | (labels_orig == 13)
        mouth_swap = (labels_swap == 11) | (labels_swap == 12) | (labels_swap == 13)

        enhanced_img_orig = img_orig.clone()

        # --- Thresholded Edge-Aware Unsharp Masking (USM) ---
        sharpen_amount = parameters.get("MouthParserStretchSharpenDecimalSlider", 0.0)

        if sharpen_amount > 0.0:
            y_ind, x_ind = torch.where(mouth_orig)
            ymin, ymax = (
                max(0, y_ind.min().item() - 15),
                min(img_orig.shape[1], y_ind.max().item() + 15),
            )
            xmin, xmax = (
                max(0, x_ind.min().item() - 15),
                min(img_orig.shape[2], x_ind.max().item() + 15),
            )

            mouth_crop = img_orig[:, ymin:ymax, xmin:xmax].clone().float()
            blurred_mouth = v2.functional.gaussian_blur(
                mouth_crop, kernel_size=5, sigma=1.0
            )
            high_freq_edges = mouth_crop - blurred_mouth

            threshold = 3.0
            mask_edges = (torch.abs(high_freq_edges) > threshold).float()

            sharpened_mouth = mouth_crop + (
                sharpen_amount * high_freq_edges * mask_edges
            )
            sharpened_mouth = torch.clamp(sharpened_mouth, 0.0, 255.0).to(
                img_orig.dtype
            )
            enhanced_img_orig[:, ymin:ymax, xmin:xmax] = sharpened_mouth

        # --- Alignment Logic ---
        y_o_full, x_o_full = torch.where(mouth_orig)
        y_s_full, x_s_full = torch.where(mouth_swap)

        w_s = (x_s_full.max() - x_s_full.min()).float()

        # The spread of the whole mouth, not its two outermost pixels.
        spread_o = x_o_full.float().std(correction=0)
        spread_s = x_s_full.float().std(correction=0)
        cy_o, cy_s = self._mouth_vertical_anchors(
            labels_orig, labels_swap, inner_orig, inner_swap
        )
        sx_o, sx_s, cx_o, cx_s, cy_o, cy_s = torch.stack(
            [
                spread_o,
                spread_s,
                x_o_full.float().mean(),
                x_s_full.float().mean(),
                cy_o,
                cy_s,
            ]
        ).tolist()

        mouthzoom = float(parameters.get("MouthParserStretchDecimalSlider", 1.05))
        if sx_o <= 0.0 or sx_s <= 0.0 or mouthzoom <= 0.0:
            return None, None

        affine_kwargs = {
            "angle": 0.0,
            "translate": [cx_s - cx_o, cy_s - cy_o],
            "scale": min(4.0, max(0.25, sx_s / sx_o * mouthzoom)),
            "shear": [0.0, 0.0],
            "center": [cx_o, cy_o],
        }

        overlay = v2.functional.affine(
            enhanced_img_orig,
            interpolation=v2.InterpolationMode.BILINEAR,
            **affine_kwargs,
        )

        # Inner mask alignment
        inner_orig_transformed = v2.functional.affine(
            inner_orig.unsqueeze(0).float(),
            interpolation=v2.InterpolationMode.NEAREST,
            **affine_kwargs,
        ).squeeze(0)

        # 1. Isolate the real content we want to keep (Original teeth/tongue)
        content_mask = torch.minimum(inner_swap.float(), inner_orig_transformed)

        content_mask_blurred = v2.functional.gaussian_blur(
            content_mask.unsqueeze(0), kernel_size=5, sigma=1.0
        ).squeeze(0)

        # 2. Destroy the fake teeth with blur (Controlled by UI Slider)
        cavity_blur_pct = parameters.get("MouthOriginalCavityBlurSlider", 15) / 100.0
        # Calculate dynamic kernel size based on mouth width and user slider
        blur_kernel = int(w_s.item() * cavity_blur_pct) | 1
        # Clamp to prevent PyTorch crash (min 3) and extreme VRAM usage (max 121)
        blur_kernel = max(3, min(121, blur_kernel))

        blurred_swap = v2.functional.gaussian_blur(
            img_swap.clone().float(), kernel_size=blur_kernel, sigma=blur_kernel / 3.0
        )

        # DARKENING: Non-linear Gamma Correction (Controlled by UI Slider)
        cavity_gamma = parameters.get("MouthOriginalCavityDarkenDecimalSlider", 1.5)
        blurred_swap_norm = blurred_swap / 255.0
        dark_cavity = torch.pow(blurred_swap_norm, cavity_gamma) * 255.0

        # 3. Composite the overlay. Blend 0 keeps the artificial cavity exactly.
        cavity_blend = float(
            parameters.get("MouthOriginalCavityBlendingDecimalSlider", 0.0)
        )
        cavity_background = dark_cavity * (1.0 - cavity_blend) + overlay * cavity_blend
        cavity_layer = overlay * content_mask_blurred + cavity_background * (
            1.0 - content_mask_blurred
        )

        # 4. WIDEN THE MASK to catch persistent edge pixels
        overlay_mask = self._dilate_binary(inner_swap.float(), 3, mode="conv")

        dynamic_kernel = int(w_s.item() * 0.15) | 1
        dynamic_kernel = max(5, min(31, dynamic_kernel))

        blurred_mask = v2.functional.gaussian_blur(
            overlay_mask.unsqueeze(0),
            kernel_size=dynamic_kernel,
            sigma=dynamic_kernel / 3.0,
        ).squeeze(0)

        # Restrict strictly to inner_swap to prevent bleeding onto the swapped lips
        # 1. Allow a maximum physical expansion of exactly 2 pixels onto the lips
        base_inner = inner_swap.float()
        allowed_bleed_region = self._dilate_binary(base_inner, 2, mode="conv")

        # 2. Blur this strict boundary slightly so it acts as a smooth braking gradient
        soft_limit = v2.functional.gaussian_blur(
            allowed_bleed_region.unsqueeze(0), kernel_size=3, sigma=2.0
        ).squeeze(0)

        # 3. Force the absolute inner mouth to remain strictly untouched (100% opaque)
        soft_limit = torch.maximum(soft_limit, base_inner)

        # 4. Multiply the final mask by this soft limit to gently but rapidly fade out any excess blur
        final_mask = blurred_mask * soft_limit

        tongue_alpha = None
        if parameters.get("RestoreTongueToggle", False):
            tongue_alpha = self._aligned_tongue_alpha(
                labels_orig,
                labels_swap,
                inner_swap,
                y_s_full,
                x_s_full,
                affine_kwargs,
                parameters,
            )

        if tongue_alpha is not None:
            overlay = overlay * tongue_alpha + cavity_layer * (1.0 - tongue_alpha)
            final_mask = torch.maximum(final_mask, tongue_alpha)
        else:
            overlay = cavity_layer

        return overlay, final_mask

    def _aligned_tongue_alpha(
        self,
        labels_orig: torch.Tensor,
        labels_swap: torch.Tensor,
        inner_swap: torch.Tensor,
        y_s_full: torch.Tensor,
        x_s_full: torch.Tensor,
        affine_kwargs: dict,
        parameters: dict,
    ) -> torch.Tensor | None:
        """Alpha of an original-mouth tongue that spills below the swapped mouth."""
        candidate_orig = ((labels_orig == 11) | (labels_orig == 13)).float()
        candidate_orig_transformed = v2.functional.affine(
            candidate_orig.unsqueeze(0),
            interpolation=v2.InterpolationMode.NEAREST,
            **affine_kwargs,
        ).squeeze(0)

        y_inner_s, _ = torch.where(inner_swap)
        cavity_s_h = (
            (y_inner_s.max() - y_inner_s.min()).float() if len(y_inner_s) > 0 else 0.0
        )
        if (
            len(y_s_full) == 0
            or candidate_orig_transformed.sum() == 0
            or cavity_s_h <= 4.0
        ):
            return None

        y_swap_bottom = y_s_full.max().float()
        mouth_s_w = (x_s_full.max() - x_s_full.min()).float() + 1e-5
        mouth_s_h = (y_s_full.max() - y_s_full.min()).float() + 1e-5

        y_coords = torch.arange(
            candidate_orig_transformed.shape[0],
            device=candidate_orig_transformed.device,
        ).view(-1, 1)
        spill_zone_mask = (y_coords > (y_swap_bottom + 2.0)).float()
        raw_spill = candidate_orig_transformed * spill_zone_mask
        y_spill, x_spill = torch.where(raw_spill > 0.5)
        if len(y_spill) <= 10 or (y_spill.max() - y_spill.min()).float() <= 4.0:
            return None

        spill_w = (x_spill.max() - x_spill.min()).float()
        spill_depth = (y_spill.max() - y_spill.min()).float()
        spill_w_ratio = spill_w / mouth_s_w
        spill_depth_ratio = spill_depth / mouth_s_h
        is_localized = spill_w_ratio < 0.70
        is_deep = spill_depth_ratio > 0.12
        is_massive = spill_depth_ratio > 0.22
        if not (is_deep and (is_localized or is_massive)):
            return None

        padding = int(mouth_s_w * 0.10)
        x_min = max(0, int(x_spill.min().item()) - padding)
        x_max = min(
            int(candidate_orig_transformed.shape[1]),
            int(x_spill.max().item()) + padding,
        )
        horizontal_mask = torch.zeros_like(candidate_orig_transformed)
        horizontal_mask[:, x_min:x_max] = 1.0
        tongue_base = candidate_orig_transformed * horizontal_mask

        upper_lip_swap = (labels_swap == 12).float()
        shield = self._dilate_binary(upper_lip_swap, 3, mode="pool")
        raw_tongue = tongue_base * (1.0 - shield)
        raw_tongue = self._dilate_binary(raw_tongue, 2, mode="pool")  # fill gaps

        tongue_np = (raw_tongue.detach().cpu().numpy() * 255).astype(np.uint8)
        contours, _ = cv2.findContours(
            tongue_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if len(contours) > 0:
            cv2.drawContours(tongue_np, contours, -1, 255, thickness=cv2.FILLED)
        tongue_device = raw_tongue.device
        raw_tongue = (
            torch.from_numpy(tongue_np).to(
                device=tongue_device, dtype=torch.float32
            )
            / 255.0
        )

        blend_val = float(parameters.get("TongueBlurDecimalSlider", 0.40))
        if blend_val > 1.0:
            blend_val = blend_val / 100.0
        blur_k = max(3, min(35, int(blend_val * 50) | 1))
        return v2.functional.gaussian_blur(
            raw_tongue.unsqueeze(0),
            kernel_size=blur_k,
            sigma=blur_k / 3.0,
        ).squeeze(0)

    @timed("Mouth")
    def get_mouth_overlay(self, swap_img, original_img, parameters):
        """
        Public helper to retrieve the mouth overlay based on UI parameters.
        Routes to original mouth alignment or swapped mouth enhancement & zoom.
        """
        if not parameters.get("MouthParserStretchToggle", False):
            return None

        labels_swap = self._faceparser_labels(swap_img, parameters)

        if parameters.get("MouthParserStretchOriginalToggle", False):
            # The user wants the ORIGINAL mouth (with Alignment and Zoom)
            labels_orig = self._faceparser_labels(original_img, parameters)
            return self._enhance_and_align_original_mouth(
                original_img, swap_img, labels_orig, labels_swap, parameters
            )
        else:
            # The user wants the SWAPPED mouth (with Upscale and Zoom)
            return self._enhance_and_align_swapped_mouth(
                swap_img, labels_swap, parameters
            )

    # --- Main Mask Processing Pipeline ---

    @timed("Face Parser")
    def process_masks_and_masks(
        self,
        swap_restorecalc: torch.Tensor,
        original_face_512: torch.Tensor,
        parameters: dict,
        control: dict,
    ) -> dict:
        """
        Generates all necessary masks (FaceParser, Mouth, Texture) based on settings.

        Args:
            swap_restorecalc: The swapped/restored face tensor.
            original_face_512: The original face tensor.
            parameters: Global parameters.
            control: UI controls.

        Returns:
            Dictionary containing the generated masks.
        """
        device = self.models_processor.get_effective_torch_device()
        mode = control.get("DilatationTypeSelection", "conv")
        result = {"swap_formask": swap_restorecalc}

        target_h, target_w = swap_restorecalc.shape[1], swap_restorecalc.shape[2]

        # OPTIMIZED: Replaced expensive class instantiation with a lightweight functional wrapper
        def resize_to_target(tensor):
            return v2.functional.resize(
                tensor,
                [target_h, target_w],
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=True,
            )

        # --- Check Requirements ---
        need_mouth_stretch = parameters.get("MouthParserStretchToggle", False)
        need_xseg_mouth_protection = parameters.get(
            "XSegExcludeInnerMouthToggle", False
        )
        need_parser = parameters.get("FaceParserEnableToggle", False) or (
            (
                parameters.get("TransferTextureEnableToggle", False)
                or parameters.get("DifferencingEnableToggle", False)
            )
            and parameters.get("ExcludeMaskEnableToggle", False)
        )
        need_parser_mouth = (
            parameters.get("DFLXSegEnableToggle", False)
            and parameters.get("XSegMouthEnableToggle", False)
            and parameters.get("DFLXSegSizeSlider", 0)
            != parameters.get("DFLXSeg2SizeSlider", 0)
        )

        labels_swap = None
        labels_orig = None

        # Determine if we need to run FaceParser
        if (
            need_parser
            or need_parser_mouth
            or need_mouth_stretch
            or need_xseg_mouth_protection
        ):
            labels_swap = self._faceparser_labels(swap_restorecalc, parameters)

        # We need Original labels if Parser/MouthStretch/ExcludeMask is active
        should_get_orig_labels = need_mouth_stretch or (
            need_parser
            and (
                parameters.get("FaceParserEnableToggle", False)
                or parameters.get("ExcludeMaskEnableToggle", False)
            )
        )

        if should_get_orig_labels:
            labels_orig = self._faceparser_labels(original_face_512, parameters)

        # FM-12: removed dead code (was triple-quoted string acting as a comment)
        # ---------- 1. MOUTH FIT & ALIGN LOGIC ----------
        # if need_mouth_stretch and labels_swap is not None:
        #     overlay, overlay_mask = self._enhance_swapped_mouth(
        #         swap_restorecalc, labels_swap, parameters
        #     )
        #
        #     if overlay is not None:
        #         if overlay.shape[1] != target_h:
        #             overlay = resize_to_target(overlay)
        #             overlay_mask = v2.Resize(
        #                 (target_h, target_w), interpolation=v2.InterpolationMode.NEAREST
        #             )(overlay_mask.unsqueeze(0)).squeeze(0)
        #
        #         result["mouth_overlay_info"] = (overlay, overlay_mask)
        #         if control.get("CommandLineDebugEnableToggle", False):
        #             print("[INFO] Mouth Align: Applied Enhanced Swapped Mouth.")
        # ---------- 1.5 XSEG MOUTH PROTECTION (NEW) ----------
        if need_xseg_mouth_protection and labels_swap is not None:
            # Class 11: Inner Mouth, 12: Upper Lip, 13: Lower Lip
            # We include lips to ensure XSeg doesn't cut into the lip boundaries.
            m = self._mask_from_labels_lut(labels_swap, [11, 12, 13])
            m = self._dilate_binary(m, 2, mode="conv")
            result["inner_mouth_protection"] = (
                resize_to_target(m.unsqueeze(0)).clamp(0, 1).squeeze()
            )

        # ---------- 2. MOUTH MASK (Grouped Optimization) ----------
        if need_parser_mouth:
            mouth = torch.zeros((512, 512), device=device, dtype=torch.float32)
            mouth_groups: dict = {}
            mouth_specs = {
                11: "XsegMouthParserSlider",
                12: "XsegUpperLipParserSlider",
                13: "XsegLowerLipParserSlider",
            }

            for cls, pname in mouth_specs.items():
                val = int(parameters.get(pname, 0))
                if val not in mouth_groups:
                    mouth_groups[val] = []
                mouth_groups[val].append(cls)

            for val, classes in mouth_groups.items():
                if val:
                    m = self._mask_from_labels_lut(labels_swap, classes)
                    m = self._dilate_binary(m, val, mode)
                    mouth = torch.maximum(mouth, m)

            result["mouth"] = resize_to_target(mouth.unsqueeze(0)).clamp(0, 1).squeeze()

        # ---------- 3. FACEPARSER MASK (Grouped Optimization) ----------
        if parameters.get("FaceParserEnableToggle", False):
            fp = torch.zeros((512, 512), device=device, dtype=torch.float32)
            fp_groups: dict = {}
            face_classes = {
                1: "FaceParserSlider",
                2: "LeftEyebrowParserSlider",
                3: "RightEyebrowParserSlider",
                4: "LeftEyeParserSlider",
                5: "RightEyeParserSlider",
                6: "EyeGlassesParserSlider",
                10: "NoseParserSlider",
                11: "MouthParserSlider",
                12: "UpperLipParserSlider",
                13: "LowerLipParserSlider",
                14: "NeckParserSlider",
                17: "HairParserSlider",
            }
            mouth_inside = parameters.get("MouthParserInsideToggle", False)

            for cls, pname in face_classes.items():
                val = int(parameters.get(pname, 0))
                if val == 0:
                    continue
                is_min = mouth_inside and cls == 11
                key = (val, is_min)
                if key not in fp_groups:
                    fp_groups[key] = []
                fp_groups[key].append(cls)

            for (val, is_min), classes in fp_groups.items():
                m1 = self._mask_from_labels_lut(labels_swap, classes)
                m1 = self._dilate_binary(m1, val, mode)

                if labels_orig is not None:
                    m2 = self._mask_from_labels_lut(labels_orig, classes)
                    if is_min:
                        comb = torch.minimum(m1, m2)
                    else:
                        comb = torch.maximum(m1, m2)
                else:
                    comb = m1
                fp = torch.maximum(fp, comb)

            if parameters.get("FaceBlurParserSlider", 0) > 0:
                b = parameters["FaceBlurParserSlider"]
                gauss = transforms.GaussianBlur(b * 2 + 1, (b + 1) * 0.2)
                fp = gauss(fp.unsqueeze(0).unsqueeze(0)).squeeze()

            mask_high_res = (1.0 - fp).unsqueeze(0)
            mask_final = resize_to_target(mask_high_res)

            if parameters.get("FaceParserBlendSlider", 0) > 0:
                mask_final = (
                    mask_final + parameters["FaceParserBlendSlider"] / 100.0
                ).clamp(0, 1)
            result["FaceParser_mask"] = mask_final

        # ---------- 4. TEXTURE / DIFFERENCING EXCLUDE ----------
        if (
            parameters.get("TransferTextureEnableToggle", False)
            or parameters.get("DifferencingEnableToggle", False)
        ) and parameters.get("ExcludeMaskEnableToggle", False):
            tex = torch.zeros((512, 512), device=device, dtype=torch.float32)
            tex_o = torch.zeros((512, 512), device=device, dtype=torch.float32)

            tex_specs = {
                1: "FaceParserTextureSlider",
                2: "EyebrowParserTextureSlider",
                3: "EyebrowParserTextureSlider",
                4: "EyeParserTextureSlider",
                5: "EyeParserTextureSlider",
                10: "NoseParserTextureSlider",
                11: "MouthParserTextureSlider",
                12: "MouthParserTextureSlider",
                13: "MouthParserTextureSlider",
                14: "NeckParserTextureSlider",
            }

            face_val = int(parameters.get(tex_specs[1], 0))
            if face_val > 0:
                blend = parameters.get("FaceParserTextureSlider", 0) / 10.0
                m_s = self._mask_from_labels_lut(labels_swap, [1]) * blend
                tex = torch.maximum(tex, m_s)
                if labels_orig is not None:
                    m_o = self._mask_from_labels_lut(labels_orig, [1]) * blend
                    tex_o = torch.maximum(tex_o, m_o)

            tex_groups: dict = {}
            for cls, pname in tex_specs.items():
                if cls == 1:
                    continue
                val = int(parameters.get(pname, 0))
                if val == 0:
                    continue
                if val not in tex_groups:
                    tex_groups[val] = []
                tex_groups[val].append(cls)

            for d, classes in tex_groups.items():
                m_s = self._mask_from_labels_lut(labels_swap, classes)
                m_o = (
                    self._mask_from_labels_lut(labels_orig, classes)
                    if labels_orig is not None
                    else torch.zeros_like(m_s)
                )

                if d > 0:
                    m_s = self._dilate_binary(m_s, d, mode)
                    m_o = self._dilate_binary(m_o, d, mode)
                    if parameters.get("FaceParserBlendTextureSlider", 0):
                        bl = parameters["FaceParserBlendTextureSlider"] / 100.0
                        m_s = (m_s + bl).clamp(0, 1)
                        m_o = (m_o + bl).clamp(0, 1)
                    tex = torch.maximum(tex, m_s)
                    tex_o = torch.maximum(tex_o, m_o)

                elif d < 0:
                    d_abs = abs(d)
                    # Grow the area that is subtracted from the texture mask.
                    m_s = self._dilate_binary(m_s, d_abs, mode)
                    m_o = self._dilate_binary(m_o, d_abs, mode)
                    if parameters.get("FaceParserBlendTextureSlider", 0):
                        bl = parameters["FaceParserBlendTextureSlider"] / 100.0
                        m_s = (m_s + bl).clamp(0, 1)
                        m_o = (m_o + bl).clamp(0, 1)
                    sub = torch.maximum(m_s, m_o)
                    tex = (tex - sub).clamp_min(0)
                    tex_o = (tex_o - sub).clamp_min(0)

            comb = torch.minimum(1.0 - tex.clamp(0, 1), 1.0 - tex_o.clamp(0, 1))
            result["texture_mask"] = comb.unsqueeze(0).clamp(0, 1)

        return result

    # --- Morphological Helpers ---

    def _get_circle_kernel(self, r: int, device: str) -> torch.Tensor:
        key = (int(r), str(device))

        # Thread-safe read
        with self._morph_cache_lock:
            k = self._morph_kernels.get(key)
            if k is not None:
                return k

        rr = int(r)

        ys, xs = torch.meshgrid(
            torch.arange(-rr, rr + 1, device=device),
            torch.arange(-rr, rr + 1, device=device),
            indexing="ij",
        )
        kernel = ((xs * xs + ys * ys) <= rr * rr).float().unsqueeze(0).unsqueeze(0)

        # Thread-safe write
        with self._morph_cache_lock:
            self._morph_kernels[key] = kernel

        return kernel

    def _dilate_binary(
        self, m: torch.Tensor, r: int, mode: str = "conv"
    ) -> torch.Tensor:
        """Applies dilation (r > 0) or erosion (r < 0) to a binary mask."""
        if r == 0:
            return m
        squeeze_back = False
        if m.dim() == 2:
            m_in = m.unsqueeze(0).unsqueeze(0)
            squeeze_back = True
        elif m.dim() == 4:
            m_in = m
        else:
            raise ValueError(f"_dilate_binary: unsupported shape {m.shape}")

        rr = abs(int(r))
        # Eroding a mask is dilating its complement.
        erode = r < 0
        if erode:
            m_in = 1.0 - m_in

        if mode == "pool":
            out = F.max_pool2d(m_in, kernel_size=2 * rr + 1, stride=1, padding=rr)
            out = (out > 0).float()
        elif mode == "iter_pool":
            out = m_in
            for _ in range(rr):
                out = F.max_pool2d(out, kernel_size=3, stride=1, padding=1)
            out = (out > 0).float()
        else:
            kernel = self._get_circle_kernel(rr, m_in.device)
            hits = F.conv2d(m_in, kernel, padding=rr)
            out = (hits > 0).float()

        if erode:
            out = 1.0 - out

        return out.squeeze(0).squeeze(0) if squeeze_back else out

    def _mask_from_labels_lut(
        self, labels: torch.Tensor, classes: list[int]
    ) -> torch.Tensor:
        """Fast binary mask generation from labels using a Lookup Table."""
        lut = torch.zeros(19, device=labels.device, dtype=torch.float32)
        if classes:
            lut[torch.tensor(classes, device=labels.device, dtype=torch.long)] = 1.0
        # FM-08: clamp labels to valid LUT range to prevent out-of-bounds indexing
        labels_safe = labels.clamp(0, 18)
        return lut[labels_safe]

    # --- Occluder & XSeg ---

    @staticmethod
    def _seg_guard_settings(parameters: dict | None) -> tuple[bool, float, float]:
        """UI overrides, with module defaults when the keys are absent.

        Disabled by default so a missing key does not alter Occluder or XSeg.
        Min Face Area is a UI percentage and is returned as a 0..1 fraction.
        """
        p = parameters or {}
        enabled = bool(p.get("SegGuardEnableToggle", False))
        min_yaw = float(p.get("SegGuardMinYawSlider", _SEG_GUARD_MIN_ABS_YAW))
        min_ratio = (
            float(
                p.get(
                    "SegGuardMinFaceRatioSlider",
                    _SEG_GUARD_MIN_FACE_RATIO * 100.0,
                )
            )
            / 100.0
        )
        return enabled, min_yaw, min_ratio

    @staticmethod
    def _seg_guard_weight(
        face_mask: torch.Tensor,
        yaw_deg: float | None,
        model: str,
        parameters: dict | None = None,
    ) -> float:
        """Continuous rescue weight in [0, 1] for a collapsed profile mask.

        face_mask must be binarized with 1 = face, so mean() is an area fraction.
        yaw_deg None keeps the model's own output. Frontal frames return before
        the device sync in .item().
        """
        enabled, min_yaw, min_ratio = FaceMasks._seg_guard_settings(parameters)
        if not enabled or min_ratio <= 0.0:
            return 0.0
        if yaw_deg is None or abs(yaw_deg) < min_yaw:
            return 0.0

        face_ratio = float(face_mask.mean().item())
        if face_ratio >= min_ratio:
            return 0.0

        ratio_span = max(min_ratio * 0.5, 1e-4)
        w_ratio = min(max((min_ratio - face_ratio) / ratio_span, 0.0), 1.0)
        if w_ratio >= 0.8 or _SEG_GUARD_YAW_RAMP_DEG <= 0.0:
            w_yaw = 1.0
        else:
            yaw_excess = max(0.0, abs(float(yaw_deg)) - min_yaw)
            w_yaw = min(1.0, 0.35 + 0.65 * (yaw_excess / _SEG_GUARD_YAW_RAMP_DEG))

        weight = round(w_yaw * w_ratio, 4)
        logger.debug(
            "%s safeguard active (weight=%.2f): face ratio %.3f < %.2f at yaw %.1f deg "
            "(min angle %.1f).",
            model,
            weight,
            face_ratio,
            min_ratio,
            yaw_deg,
            min_yaw,
        )
        return weight

    @staticmethod
    def _seg_model_degraded(
        face_mask: torch.Tensor,
        yaw_deg: float | None,
        model: str,
        parameters: dict | None = None,
    ) -> bool:
        """True when the profile safeguard would reinforce this mask."""
        return (
            FaceMasks._seg_guard_weight(face_mask, yaw_deg, model, parameters) > 0.0
        )

    @timed("Occlusion Mask")
    @torch.no_grad()
    def apply_occlusion(
        self,
        img,
        amount,
        parameters=None,
        original_face_512=None,
        yaw_deg: float | None = None,
    ):
        """
        Runs the Occluder model to mask out obstacles (hands, microphones, etc.).
        Includes logic to protect the inner mouth (tongue/teeth) from being occluded.

        If the model collapses on an extreme profile, the mask is lifted toward
        fully clear by the safeguard weight. A weight of 1 returns a full clear
        mask before morphology. Pass yaw_deg to enable that guard.
        """
        img = img.to(
            dtype=torch.float32,
            device=self.models_processor.get_effective_torch_device(),
        ).div(255)
        img = torch.unsqueeze(img, 0).contiguous()

        model_name = "Occluder"
        ort_session = self.models_processor.get_onnx_session(model_name)
        if not ort_session:
            ort_session = self.models_processor.load_model(model_name)
            if ort_session:
                self.active_models.add(model_name)
        if not ort_session:
            return torch.ones(
                (1, 256, 256),
                dtype=torch.float32,
                device=self.models_processor.get_effective_torch_device(),
            )

        td_occ = self.models_processor.get_ort_io_torch_dtype(
            model_name, "output", is_output=True, session=ort_session
        )
        outpred = torch.ones(
            (1, 1, 256, 256),
            dtype=td_occ,
            device=self.models_processor.get_effective_torch_device(),
        ).contiguous()

        self.run_occluder(img, outpred)

        outpred = torch.squeeze(outpred)
        # Binarize: True(1) = Face, False(0) = Occlusion
        outpred_binary = (outpred > 0).type(torch.float32)

        guard_weight = self._seg_guard_weight(
            outpred_binary, yaw_deg, "Occluder", parameters
        )
        if guard_weight >= 1.0:
            return torch.ones_like(outpred_binary).unsqueeze(0)

        outpred = torch.unsqueeze(outpred_binary, 0)

        # --- TONGUE PRIORITY LOGIC ---
        # Ensures that objects inside the mouth (tongue, smoke) are not masked out
        # if the user enabled "OccluderTonguePriority".
        protected_mouth_region = None

        if (
            parameters is not None
            and parameters.get("OccluderTonguePriorityToggle", False)
            and original_face_512 is not None
        ):
            # 1. Get FaceParser labels for original face
            labels = self._faceparser_labels(original_face_512, parameters)

            # 2. Extract Inner Mouth (Class 11)
            mouth_mask = self._mask_from_labels_lut(labels, [11])

            # 3. Resize to 256x256 to match occluder
            mouth_mask_input = mouth_mask.unsqueeze(0).unsqueeze(0)
            mouth_mask_256 = F.interpolate(
                mouth_mask_input, size=(256, 256), mode="nearest"
            ).squeeze(0)

            # 4. Identify "Obstacle in Mouth"
            protected_mouth_region = (outpred < 0.5) * (mouth_mask_256 > 0.5)

        # Standard Morphology (Size Slider)
        if amount > 0:
            with self._kernel_cache_lock:
                if "3x3" not in self._kernel_cache:
                    self._kernel_cache["3x3"] = torch.ones(
                        (1, 1, 3, 3),
                        dtype=torch.float32,
                        device=self.models_processor.get_effective_torch_device(),
                    )
                kernel = self._kernel_cache["3x3"]

            for _ in range(int(amount)):
                outpred = torch.nn.functional.conv2d(outpred, kernel, padding=(1, 1))
                outpred = torch.clamp(outpred, 0, 1)

            outpred = torch.squeeze(outpred)

        if amount < 0:
            outpred = torch.neg(outpred)
            outpred = torch.add(outpred, 1)
            kernel = torch.ones(
                (1, 1, 3, 3),
                dtype=torch.float32,
                device=self.models_processor.get_effective_torch_device(),
            )

            for _ in range(int(-amount)):
                outpred = torch.nn.functional.conv2d(outpred, kernel, padding=(1, 1))
                outpred = torch.clamp(outpred, 0, 1)

            outpred = torch.squeeze(outpred)
            outpred = torch.neg(outpred)
            outpred = torch.add(outpred, 1)

        outpred = torch.reshape(outpred, (1, 256, 256))

        # --- RESTORE PROTECTED REGION ---
        if protected_mouth_region is not None:
            # Explicit float cast to avoid boolean subtraction error
            outpred = outpred * (1.0 - protected_mouth_region.float())

        if guard_weight > 0.0:
            outpred = outpred + guard_weight * (1.0 - outpred)

        return outpred

    def run_occluder(self, image, output):
        model_name = "Occluder"
        ort_session = self.models_processor.get_onnx_session(model_name)

        if not ort_session:
            ort_session = self.models_processor.load_model(model_name)
            if ort_session:
                self.active_models.add(model_name)

        # FM-01: guard against None model
        if not ort_session:
            return

        io_binding = ort_session.io_binding()
        image = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            "img",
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

        is_lazy_build = self.models_processor.check_and_clear_pending_build(model_name)
        if is_lazy_build:
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
            )

        try:
            # PRE-INFERENCE SYNC
            if self.models_processor.uses_cuda_ep_for_thread():
                torch.cuda.current_stream().synchronize()
            elif self.models_processor.device != "cpu":
                self.models_processor.syncvec.cpu()

            self.models_processor.run_session_with_iobinding(ort_session, io_binding)

        finally:
            if is_lazy_build:
                self.models_processor.hide_build_dialog.emit()

    def run_faceparser(self, img, out):
        """
        Robust runner for FaceParser that bypasses generic run_onnx
        to avoid 'features' NodeArg error.
        """
        model_key = "FaceParser"

        # 1. Try TensorRT Execution first (Preferred)
        if hasattr(self.models_processor, "models_trt"):
            trt_model = self.models_processor.get_trt_native_model(model_key)
            if trt_model is not None:
                with self.models_processor.torch_model_run():
                    trt_model.run(img, out)
                return

        # 2. Try ONNX Runtime Execution
        session = self.models_processor.get_onnx_session(model_key)

        if session is None:
            session = self.models_processor.load_model(model_key)

        if session is not None:
            try:
                outs_meta = session.get_outputs()
                output_names = [x.name for x in outs_meta]
                input_name = session.get_inputs()[0].name
                dev = self.models_processor.get_effective_torch_device()
                # PERF-003: CUDA ORT — IOBinding avoids D2H→run→H2D round-trip through NumPy.
                if (
                    str(dev).startswith("cuda")
                    and torch.cuda.is_available()
                    and img.is_cuda
                ):
                    io = session.io_binding()
                    self.models_processor.bind_ort_io_input(
                        io,
                        model_key,
                        input_name,
                        img,
                        session=session,
                    )
                    prim = output_names[0]
                    self.models_processor.bind_ort_io_output(
                        io,
                        model_key,
                        prim,
                        out,
                        session=session,
                    )
                    for name in output_names[1:]:
                        self.models_processor.bind_ort_output_dynamic(io, name)
                    is_lazy = self.models_processor.check_and_clear_pending_build(
                        model_key
                    )
                    if is_lazy:
                        self.models_processor.show_build_dialog.emit(
                            "Finalizing TensorRT Build",
                            f"Performing first-run inference for:\n{model_key}\n\nThis may take several minutes.",
                        )
                    try:
                        if self.models_processor.uses_cuda_ep_for_thread():
                            torch.cuda.current_stream().synchronize()
                        elif self.models_processor.device != "cpu":
                            self.models_processor.syncvec.cpu()
                        self.models_processor.run_session_with_iobinding(session, io)
                    finally:
                        if is_lazy:
                            self.models_processor.hide_build_dialog.emit()
                else:
                    img_np = img.detach().cpu().numpy() if img.is_cuda else img.numpy()
                    result = session.run(output_names, {input_name: img_np})[0]
                    out.copy_(torch.from_numpy(np.asarray(result)).to(out.device))
            except Exception as e:
                print(f"[ERROR] run_faceparser (ONNX) failed: {e}")
        else:
            print("[ERROR] FaceParser model not found or failed to load.")

    @timed("DFL XSeg Mask")
    def apply_dfl_xseg(
        self,
        img: torch.Tensor,
        amount: float,
        mouth: torch.Tensor,
        parameters: dict,
        inner_mouth_mask: torch.Tensor | None = None,
        yaw_deg: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Runs DFL XSeg. Returned masks use 0 = Face and 1 = background/obstacle.

        Pass yaw_deg to reinforce a collapsed profile mask with a soft inner-face oval.
        """
        import cv2

        # FM-07: use .get() for all parameter accesses to avoid KeyError
        amount2 = -parameters.get("DFLXSeg2SizeSlider", 0)
        amount_calc = -parameters.get("BackgroundParserTextureSlider", 0)
        exclude_obstacles = parameters.get("XSegExcludeInnerObstaclesToggle", False)

        dev = self.models_processor.get_effective_torch_device()
        img = img.to(dtype=torch.float32, device=dev).div(255)
        img = torch.unsqueeze(img, 0).contiguous()
        ort_session = self.models_processor.get_onnx_session("XSeg")
        if ort_session is None:
            ort_session = self.models_processor.load_model("XSeg")
        if ort_session is None:
            empty = torch.zeros(
                (1, 256, 256),
                dtype=torch.float32,
                device=self.models_processor.get_effective_torch_device(),
            )
            return empty, empty, empty, empty
        td_xseg = self.models_processor.get_ort_io_torch_dtype(
            "XSeg", "out_mask:0", is_output=True, session=ort_session
        )
        dev = self.models_processor.get_effective_torch_device()
        outbuf = torch.ones((1, 1, 256, 256), dtype=td_xseg, device=dev).contiguous()

        self.run_dfl_xseg(img, outbuf)

        outpred = outbuf.squeeze().float()

        outpred = torch.clamp(outpred, min=0.0, max=1.0)
        outpred[outpred < 0.1] = 0

        # Measure binarized area, then blend a collapsed profile toward a soft
        # inner-face oval before Size/Blur/Mouth. Returning four zero masks here
        # used to skip that pipeline and sample the crop corners.
        guard_weight = self._seg_guard_weight(
            (outpred > 0.5).type(torch.float32), yaw_deg, "DFL XSeg", parameters
        )
        if guard_weight > 0.0:
            fallback_face = (
                self.soft_oval_mask(
                    256,
                    256,
                    center=(128, 128),
                    radius_x=88,
                    radius_y=108,
                    feather_radius=20,
                )
                .to(device=outpred.device, dtype=outpred.dtype)
                .squeeze()
            )
            outpred = torch.maximum(outpred, fallback_face * guard_weight)

        # Invert: Face becomes 0, Background/Obstacles become 1
        outpred = 1.0 - outpred
        outpred = torch.unsqueeze(outpred, 0).type(torch.float32)

        if amount2 != amount:
            outpred2 = outpred.clone()

        needs_smart_expand_1 = (amount < 0) and exclude_obstacles
        needs_smart_expand_2 = (amount2 != amount and amount2 < 0) and exclude_obstacles

        true_obstacles = None
        if needs_smart_expand_1 or needs_smart_expand_2:
            face_mask = 1.0 - outpred
            mask_np_uint8 = (face_mask.squeeze() * 255).to(torch.uint8).cpu().numpy()

            contours, _ = cv2.findContours(
                mask_np_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            hull_mask_np = mask_np_uint8.copy()
            if len(contours) > 0:
                largest_contour = max(contours, key=cv2.contourArea)
                hull = cv2.convexHull(largest_contour)
                cv2.drawContours(hull_mask_np, [hull], -1, 255, thickness=cv2.FILLED)

            raw_obstacles_np = cv2.bitwise_and(
                hull_mask_np, cv2.bitwise_not(mask_np_uint8)
            )

            kernel_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            true_obstacles_np = cv2.morphologyEx(
                raw_obstacles_np, cv2.MORPH_OPEN, kernel_morph
            )

            true_obstacles = (
                torch.from_numpy(true_obstacles_np).to(
                    device=outpred.device, dtype=torch.float32, non_blocking=True
                )
                / 255.0
            )
            true_obstacles = true_obstacles.unsqueeze(0)

        if amount > 0:
            r = int(amount)
            k = 2 * r + 1
            outpred = F.max_pool2d(outpred, kernel_size=k, stride=1, padding=r)
            outpred = outpred.clamp(0.0, 1.0)

        elif amount < 0:
            r = int(-amount)
            k = 2 * r + 1

            if exclude_obstacles and true_obstacles is not None:
                shield_r = max(1, r // 2)
                shield_k = 2 * shield_r + 1

                face_mask = 1.0 - outpred
                dilated_face = F.max_pool2d(
                    face_mask, kernel_size=k, stride=1, padding=r
                )
                shield = F.max_pool2d(
                    true_obstacles, kernel_size=shield_k, stride=1, padding=shield_r
                )

                expanded_safe = torch.clamp(dilated_face - shield, 0.0, 1.0)
                final_face = torch.maximum(face_mask, expanded_safe)

                outpred = 1.0 - final_face
                outpred = outpred.clamp(0.0, 1.0)
            else:
                outpred = 1.0 - outpred
                outpred = F.max_pool2d(outpred, kernel_size=k, stride=1, padding=r)
                outpred = 1.0 - outpred
                outpred = outpred.clamp(0.0, 1.0)

        # Derivar las máscaras de cálculo (color stats) DESPUÉS del procesado
        # de tamaño, pero ANTES del blur. Así las estadísticas de color nunca
        # muestrean píxeles de fondo excluidos. (importado de dev edc27bf)
        outpred_calc = torch.where(outpred < 0.5, 0.0, 1.0).float()
        outpred_calc_dill = outpred_calc.clone()

        blur_amount = parameters.get("OccluderXSegBlurSlider", 0)
        if blur_amount > 0:
            k_size = blur_amount * 2 + 1
            sigma = (blur_amount + 1) * 0.2
            outpred = v2.functional.gaussian_blur(
                outpred, [k_size, k_size], [sigma, sigma]
            )

        outpred_noFP = outpred.clone()
        if amount2 != amount:
            if amount2 > 0:
                r2 = int(amount2)
                k2 = 2 * r2 + 1
                outpred2 = F.max_pool2d(outpred2, kernel_size=k2, stride=1, padding=r2)
                outpred2 = outpred2.clamp(0.0, 1.0)

            elif amount2 < 0:
                r2 = int(-amount2)
                k2 = 2 * r2 + 1

                if exclude_obstacles and true_obstacles is not None:
                    shield_r2 = max(1, r2 // 2)
                    shield_k2 = 2 * shield_r2 + 1

                    face_mask2 = 1.0 - outpred2
                    dilated_face2 = F.max_pool2d(
                        face_mask2, kernel_size=k2, stride=1, padding=r2
                    )
                    shield2 = F.max_pool2d(
                        true_obstacles,
                        kernel_size=shield_k2,
                        stride=1,
                        padding=shield_r2,
                    )

                    expanded_safe2 = torch.clamp(dilated_face2 - shield2, 0.0, 1.0)
                    final_face2 = torch.maximum(face_mask2, expanded_safe2)

                    outpred2 = 1.0 - final_face2
                    outpred2 = outpred2.clamp(0.0, 1.0)
                else:
                    outpred2 = 1.0 - outpred2
                    outpred2 = F.max_pool2d(
                        outpred2, kernel_size=k2, stride=1, padding=r2
                    )
                    outpred2 = 1.0 - outpred2
                    outpred2 = outpred2.clamp(0.0, 1.0)

            blur_amount2 = parameters.get("XSeg2BlurSlider", 0)
            if blur_amount2 > 0:
                k_size2 = blur_amount2 * 2 + 1
                sigma2 = (blur_amount2 + 1) * 0.2
                outpred2 = v2.functional.gaussian_blur(
                    outpred2, [k_size2, k_size2], [sigma2, sigma2]
                )

            # ``mouth`` is a plain 0 when no mouth parser mask is available.
            if isinstance(mouth, torch.Tensor):
                # Feather the transition: a hard boolean swap leaves a visible seam.
                mouth_alpha = (mouth > 0.01).to(outpred)
                if blur_amount2 > 0:
                    mouth_alpha = v2.functional.gaussian_blur(
                        mouth_alpha.reshape(1, 1, *mouth_alpha.shape[-2:]),
                        [k_size2, k_size2],
                        [sigma2, sigma2],
                    ).reshape(mouth_alpha.shape)
                outpred = torch.lerp(outpred, outpred2, mouth_alpha.clamp(0.0, 1.0))

        outpred = torch.reshape(outpred, (1, 256, 256))

        if inner_mouth_mask is not None:
            outpred = outpred * (1.0 - inner_mouth_mask)
            if outpred_noFP.dim() == 2:
                outpred_noFP = outpred_noFP.unsqueeze(0)
            outpred_noFP = outpred_noFP * (1.0 - inner_mouth_mask)

        if parameters.get("BgExcludeEnableToggle", False) and amount_calc != 0:
            if amount_calc > 0:
                r2 = int(amount_calc)
                k2 = 2 * r2 + 1
                outpred_calc_dill = F.max_pool2d(
                    outpred_calc_dill, kernel_size=k2, stride=1, padding=r2
                )
                outpred_calc_dill = outpred_calc_dill.clamp(0.0, 1.0)
                bg_blur = parameters.get("BGExcludeBlurAmountSlider", 0)
                if bg_blur > 0:
                    k_bg = bg_blur * 2 + 1
                    s_bg = (bg_blur + 1) * 0.2
                    outpred_calc_dill = v2.functional.gaussian_blur(
                        outpred_calc_dill.type(torch.float32),
                        [k_bg, k_bg],
                        [s_bg, s_bg],
                    )
                outpred_calc_dill = outpred_calc_dill.clamp(0.0, 1.0)
            elif amount_calc < 0:
                r2 = int(-amount_calc)
                k2 = 2 * r2 + 1
                outpred_calc_dill = 1.0 - outpred_calc_dill
                outpred_calc_dill = F.max_pool2d(
                    outpred_calc_dill, kernel_size=k2, stride=1, padding=r2
                )
                outpred_calc_dill = 1.0 - outpred_calc_dill
                bg_blur = parameters.get("BGExcludeBlurAmountSlider", 0)
                if bg_blur > 0:
                    orig = outpred_calc_dill.clone()
                    k_bg = bg_blur * 2 + 1
                    s_bg = (bg_blur + 1) * 0.2
                    outpred_calc_dill = v2.functional.gaussian_blur(
                        outpred_calc_dill.type(torch.float32),
                        [k_bg, k_bg],
                        [s_bg, s_bg],
                    )
                    outpred_calc_dill = torch.max(outpred_calc_dill, orig)
                outpred_calc_dill = outpred_calc_dill.clamp(0.0, 1.0)

        return outpred, outpred_calc, outpred_calc_dill, outpred_noFP

    def run_dfl_xseg(self, image, output):
        model_name = "XSeg"
        ort_session = self.models_processor.get_onnx_session(model_name)
        if not ort_session:
            ort_session = self.models_processor.load_model(model_name)

        if not ort_session:
            return

        io_binding = ort_session.io_binding()
        image = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            "in_face:0",
            image,
            session=ort_session,
        )
        self.models_processor.bind_ort_io_output(
            io_binding,
            model_name,
            "out_mask:0",
            output,
            session=ort_session,
        )

        is_lazy_build = self.models_processor.check_and_clear_pending_build(model_name)
        if is_lazy_build:
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
            )

        try:
            # PRE-INFERENCE SYNC
            if self.models_processor.uses_cuda_ep_for_thread():
                torch.cuda.current_stream().synchronize()
            elif self.models_processor.device != "cpu":
                self.models_processor.syncvec.cpu()

            self.models_processor.run_session_with_iobinding(ort_session, io_binding)

        finally:
            if is_lazy_build:
                self.models_processor.hide_build_dialog.emit()

    def run_onnx(self, image_tensor, output_tensor, model_key):
        sess = self.models_processor.get_onnx_session(model_key)
        if sess is None:
            sess = self.models_processor.load_model(model_key)

        # FM-02: guard against None model
        if sess is None:
            return output_tensor

        image_tensor = image_tensor.contiguous()
        io_binding = sess.io_binding()

        # FM-02: use dynamic node names instead of hardcoded "input" / "features"
        input_name = sess.get_inputs()[0].name
        output_name = sess.get_outputs()[0].name

        image_tensor = self.models_processor.bind_ort_io_input(
            io_binding,
            model_key,
            input_name,
            image_tensor,
            session=sess,
        )
        self.models_processor.bind_ort_io_output(
            io_binding,
            model_key,
            output_name,
            output_tensor,
            session=sess,
        )

        is_lazy_build = self.models_processor.check_and_clear_pending_build(model_key)
        if is_lazy_build:
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_key}\n\nThis may take several minutes.",
            )

        try:
            # PRE-INFERENCE SYNC
            if self.models_processor.uses_cuda_ep_for_thread():
                torch.cuda.current_stream().synchronize()
            elif self.models_processor.device != "cpu":
                self.models_processor.syncvec.cpu()

            self.models_processor.run_session_with_iobinding(sess, io_binding)

        finally:
            if is_lazy_build:
                self.models_processor.hide_build_dialog.emit()

        return output_tensor

    @timed("Text Masking")
    def run_CLIPs(self, img, CLIPText, CLIPAmount):
        device = img.device
        # --- OPTIMIZATION: Double-Checked Locking Pattern ---
        # Ensures the model is only loaded ONCE in VRAM, preventing Memory Leaks.
        # The first 'if' avoids lock overhead for 99% of frames.
        if not self.models_processor.clip_session:
            with self._clip_load_lock:
                # Check again inside the lock in case another thread already loaded it
                if not self.models_processor.clip_session:
                    self.models_processor.clip_session = CLIPDensePredT(
                        version="ViT-B/16", reduce_dim=64, complex_trans_conv=True
                    )
                    self.models_processor.clip_session.eval()
                    self.models_processor.clip_session.load_state_dict(
                        torch.load(
                            f"{models_dir}/rd64-uni-refined.pth", weights_only=True
                        ),
                        strict=False,
                    )
                    self.models_processor.clip_session.to(device)

        clip_mask = torch.ones((352, 352), device=device)

        # OPTIMIZED: Direct functional tensor operations (no Compose CPU overhead)
        img_float = img.float() / 255.0
        CLIPimg = v2.functional.resize(img_float, [352, 352], antialias=True)
        CLIPimg = v2.functional.normalize(
            CLIPimg, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
        CLIPimg = CLIPimg.unsqueeze(0).contiguous().to(device)

        if CLIPText != "":
            prompts = CLIPText.split(",")
            with torch.no_grad(), self.models_processor.torch_model_run():
                preds = self.models_processor.clip_session(
                    CLIPimg.repeat(len(prompts), 1, 1, 1), prompts
                )[0]

            clip_mask = 1 - torch.sigmoid(preds[0][0])
            for i in range(len(prompts) - 1):
                clip_mask *= 1 - torch.sigmoid(preds[i + 1][0])

            thresh = CLIPAmount / 100.0
            clip_mask = (clip_mask > thresh).float()

        return clip_mask.unsqueeze(0)

    # --- Restoration Helpers (Eyes/Mouth) ---

    def soft_oval_mask(
        self,
        height,
        width,
        center,
        radius_x,
        radius_y,
        feather_radius=None,
        device=None,
    ):
        rx = max(int(radius_x), 1)
        ry = max(int(radius_y), 1)
        if feather_radius is None:
            feather_radius = max(rx, ry) // 2
        fr = max(int(feather_radius), 1)

        # FM-09: include device in the cache key and create tensors on the correct device
        _device = (
            device
            if device is not None
            else self.models_processor.get_effective_torch_device()
        )
        cache_key = (height, width, str(_device))

        # Thread-safe read and write
        with self._meshgrid_cache_lock:
            if cache_key in self._meshgrid_cache:
                y, x = self._meshgrid_cache[cache_key]
            else:
                y, x = torch.meshgrid(
                    torch.arange(height, device=_device),
                    torch.arange(width, device=_device),
                    indexing="ij",
                )
                self._meshgrid_cache[cache_key] = (y, x)

        normalized_distance = torch.sqrt(
            ((x - center[0]) / rx) ** 2 + ((y - center[1]) / ry) ** 2
        )
        mask = torch.clamp((1 - normalized_distance) * (rx / fr), 0, 1)
        return mask

    @timed("Restore Eyes/Mouth")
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
        left_mouth = np.array([int(val) for val in kpss_orig[3]])
        right_mouth = np.array([int(val) for val in kpss_orig[4]])

        mouth_center = (left_mouth + right_mouth) // 2
        mouth_base_radius = int(np.linalg.norm(left_mouth - right_mouth) * size_factor)

        radius_x = int(mouth_base_radius * radius_factor_x)
        radius_y = int(mouth_base_radius * radius_factor_y)

        mouth_center[0] += x_offset
        mouth_center[1] += y_offset

        ymin = max(0, mouth_center[1] - radius_y)
        ymax = min(img_orig.size(1), mouth_center[1] + radius_y)
        xmin = max(0, mouth_center[0] - radius_x)
        xmax = min(img_orig.size(2), mouth_center[0] + radius_x)

        if ymax <= ymin or xmax <= xmin:
            return img_swap

        mouth_region_orig = img_orig[:, ymin:ymax, xmin:xmax]
        mouth_mask = self.soft_oval_mask(
            ymax - ymin,
            xmax - xmin,
            # Relative to the clipped region, so the oval stays on the mouth.
            (mouth_center[0] - xmin, mouth_center[1] - ymin),
            radius_x,
            radius_y,
            feather_radius,
        ).to(img_orig.device)

        target_ymin = ymin
        target_ymax = ymin + mouth_region_orig.size(1)
        target_xmin = xmin
        target_xmax = xmin + mouth_region_orig.size(2)

        img_swap_mouth = img_swap[:, target_ymin:target_ymax, target_xmin:target_xmax]
        blended_mouth = (
            blend_alpha * img_swap_mouth + (1 - blend_alpha) * mouth_region_orig
        )

        img_swap[:, target_ymin:target_ymax, target_xmin:target_xmax] = (
            mouth_mask * blended_mouth + (1 - mouth_mask) * img_swap_mouth
        )
        return img_swap

    @timed("Restore Eyes/Mouth")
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
        left_eye = np.array([int(val) for val in kpss_orig[0]])
        right_eye = np.array([int(val) for val in kpss_orig[1]])

        left_eye[0] += x_offset
        right_eye[0] += x_offset
        left_eye[1] += y_offset
        right_eye[1] += y_offset

        eye_distance = np.linalg.norm(left_eye - right_eye)
        base_eye_radius = int(eye_distance / size_factor)

        radius_x = int(base_eye_radius * radius_factor_x)
        radius_y = int(base_eye_radius * radius_factor_y)

        left_eye[0] += eye_spacing_offset
        right_eye[0] -= eye_spacing_offset

        def extract_and_blend_eye(
            eye_center,
            radius_x,
            radius_y,
            img_orig,
            img_swap,
            blend_alpha,
            feather_radius,
        ):
            ymin = max(0, eye_center[1] - radius_y)
            ymax = min(img_orig.size(1), eye_center[1] + radius_y)
            xmin = max(0, eye_center[0] - radius_x)
            xmax = min(img_orig.size(2), eye_center[0] + radius_x)

            if ymax <= ymin or xmax <= xmin:
                return

            eye_region_orig = img_orig[:, ymin:ymax, xmin:xmax]
            eye_mask = self.soft_oval_mask(
                ymax - ymin,
                xmax - xmin,
                (eye_center[0] - xmin, eye_center[1] - ymin),
                radius_x,
                radius_y,
                feather_radius,
            ).to(img_orig.device)

            target_ymin = ymin
            target_ymax = ymin + eye_region_orig.size(1)
            target_xmin = xmin
            target_xmax = xmin + eye_region_orig.size(2)

            img_swap_eye = img_swap[:, target_ymin:target_ymax, target_xmin:target_xmax]
            blended_eye = (
                blend_alpha * img_swap_eye + (1 - blend_alpha) * eye_region_orig
            )

            img_swap[:, target_ymin:target_ymax, target_xmin:target_xmax] = (
                eye_mask * blended_eye + (1 - eye_mask) * img_swap_eye
            )

        extract_and_blend_eye(
            left_eye,
            radius_x,
            radius_y,
            img_orig,
            img_swap,
            blend_alpha,
            feather_radius,
        )
        extract_and_blend_eye(
            right_eye,
            radius_x,
            radius_y,
            img_orig,
            img_swap,
            blend_alpha,
            feather_radius,
        )

        return img_swap

    # --- Difference & Perceptual Loss ---

    @timed("Differencing")
    def apply_fake_diff(
        self,
        swapped_face,
        original_face,
        lower_thresh,
        lower_value,
        upper_thresh,
        upper_value,
        middle_value,
        parameters,
    ):
        """
        Calculates a fake difference map based on pixel-wise absolute difference.
        Used for VGG mask emulation when VGG is disabled.
        """
        diff = torch.abs(swapped_face - original_face)

        # OPTIMIZED: Deterministic strided slicing instead of random sampling.
        # Eliminates CUDA RNG initialization overhead and prevents temporal mask flickering.
        sample = diff.view(-1)[::10]
        diff_max = torch.quantile(sample, 0.99)
        diff = torch.clamp(diff, max=diff_max)

        diff_min = diff.min()
        diff_max = diff.max()
        # FM-03: guard against division by zero when diff_min == diff_max
        diff_norm = (diff - diff_min) / (diff_max - diff_min + 1e-6)

        diff_mean = diff_norm.mean(dim=0)
        scale = diff_mean / lower_thresh
        result = torch.where(
            diff_mean < lower_thresh,
            lower_value + scale * (middle_value - lower_value),
            # FM-04: use zeros_like instead of empty_like to avoid uninitialized memory
            torch.zeros_like(diff_mean),
        )

        middle_scale = (diff_mean - lower_thresh) / (upper_thresh - lower_thresh)
        result = torch.where(
            (diff_mean >= lower_thresh) & (diff_mean <= upper_thresh),
            middle_value + middle_scale * (upper_value - middle_value),
            result,
        )

        above_scale = (diff_mean - upper_thresh) / (1 - upper_thresh)
        result = torch.where(
            diff_mean > upper_thresh,
            upper_value + above_scale * (1 - upper_value),
            result,
        )

        return result.unsqueeze(0)

    @timed("Differencing")
    def apply_perceptual_diff_onnx(
        self,
        swapped_face,
        original_face,
        swap_mask,
        lower_thresh,
        lower_value,
        upper_thresh,
        upper_value,
        middle_value,
        feature_layer,
        ExcludeVGGMaskEnableToggle,
    ):
        """
        Calculates perceptual difference using VGG features (ONNX).
        Returns both the mapped mask and the raw normalized difference texture.
        """
        feature_shapes = {
            "combo_relu3_3_relu3_1": (1, 512, 128, 128),
        }

        model_key = feature_layer
        if not self.models_processor.get_onnx_session(model_key):
            self.models_processor.load_model(model_key)
            self.active_models.add(model_key)

        def preprocess(img):
            img = img.clone().float() / 255.0
            mean = _VGG_MEAN.to(img.device)
            std = _VGG_STD.to(img.device)
            return ((img - mean) / std).unsqueeze(0).contiguous()

        swapped = preprocess(swapped_face)
        original = preprocess(original_face)

        sess = self.models_processor.get_onnx_session(model_key)
        if sess is None:
            return (
                torch.zeros_like(swap_mask, dtype=torch.float32),
                torch.zeros_like(swap_mask, dtype=torch.float32),
            )
        out0 = sess.get_outputs()[0].name
        td_feat = self.models_processor.get_ort_io_torch_dtype(
            model_key, out0, is_output=True, session=sess
        )
        shape = feature_shapes[feature_layer]
        outpred = torch.empty(shape, dtype=td_feat, device=swapped.device)
        outpred2 = torch.empty_like(outpred)
        swapped_feat = self.run_onnx(swapped, outpred, model_key)
        original_feat = self.run_onnx(original, outpred2, model_key)

        diff_map = torch.abs(swapped_feat.float() - original_feat.float()).mean(dim=1)[
            0
        ]
        diff_map = diff_map * swap_mask.squeeze(0)

        # OPTIMIZED: Deterministic strided slicing instead of random sampling.
        # Eliminates CUDA RNG initialization overhead and prevents temporal mask flickering.
        sample = diff_map.view(-1)[::10]
        diff_max = torch.quantile(sample, 0.99)
        diff_map = torch.clamp(diff_map, max=diff_max)

        diff_min, diff_max = diff_map.amin(), diff_map.amax()
        diff_norm = (diff_map - diff_min) / (diff_max - diff_min + 1e-6)

        diff_norm_texture = diff_norm.clone()

        if ExcludeVGGMaskEnableToggle:
            eps = 1e-6
            inv_lower = 1.0 / max(lower_thresh, eps)
            inv_mid = 1.0 / max((upper_thresh - lower_thresh), eps)
            inv_high = 1.0 / max((1.0 - upper_thresh), eps)

            res_low = lower_value + diff_norm * inv_lower * (middle_value - lower_value)
            res_mid = middle_value + (diff_norm - lower_thresh) * inv_mid * (
                upper_value - middle_value
            )
            res_high = upper_value + (diff_norm - upper_thresh) * inv_high * (
                1.0 - upper_value
            )

            result = torch.where(
                diff_norm < lower_thresh,
                res_low,
                torch.where(diff_norm > upper_thresh, res_high, res_mid),
            )
        else:
            result = diff_norm

        return result.unsqueeze(0), diff_norm_texture.unsqueeze(0)
