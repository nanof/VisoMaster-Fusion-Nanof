import math
import threading
from collections import OrderedDict
from typing import TYPE_CHECKING, Callable

import torch
import torch.nn.functional as F
import numpy as np
from torchvision.transforms import v2
from app.helpers.nvidia_framegen import NvidiaFrameGenerator
from app.helpers.nvidia_upscale import NvidiaUpscaler
from app.processors.step_times import timed
from app.processors.utils import faceutil

if TYPE_CHECKING:
    from app.processors.models_processor import ModelsProcessor

# Preview frame interpolation (TensorStack/RIFE ONNX): img0, img1, timestep -> output
RIFE_PREVIEW_MODEL_NAME = "RifePreviewInterp"
RIFE_PREVIEW_MODEL_NAMES = ("RifePreviewInterp", "RifePreviewInterpAlt")
_RIFE_ALIGN = 32


class FrameEnhancers:
    """
    Manages frame enhancement (upscaling, colorization) models and processes.

    This class handles model loading, tiling for large images, and execution
    of various ONNX models (RealESRGAN, BSRGan, SPAN, Deoldify, DDColor, etc.).
    ``CAS-Light`` is a GPU tensor pass (estilo AMD CAS / filtro de fragment shader),
    sin ONNX: útil para nitidez en tiempo real en vista previa y exportación.
    """

    def __init__(self, models_processor: "ModelsProcessor"):
        """
        Initializes the FrameEnhancers class.

        Args:
            models_processor (ModelsProcessor): The central processor that manages
                                               model loading, unloading, and execution.
        """
        self.models_processor = models_processor
        self.current_enhancer_model = None  # Tracks the currently active enhancer model
        self.current_rife_preview_model: str | None = None
        # Preview frame generation with the optional nvidia-vfx package.
        self._nvidia_framegen: NvidiaFrameGenerator | None = None
        self._nvidia_framegen_lock = threading.Lock()
        # Upscaler for sources smaller than the input resolution target.
        self._nvidia_upscaler: NvidiaUpscaler | None = None
        self._nvidia_upscaler_lock = threading.Lock()
        self.model_map = {
            # Maps user-facing names to internal model keys (used in models_processor)
            "RealEsrgan-x2-Plus": "RealEsrganx2Plus",
            "RealEsrgan-x4-Plus": "RealEsrganx4Plus",
            "BSRGan-x2": "BSRGANx2",
            "BSRGan-x4": "BSRGANx4",
            "UltraSharp-x4": "UltraSharpx4",
            "UltraMix-x4": "UltraMixx4",
            "SPAN-4x": "SPANx4Nomo",
            "SPAN-F-4x": "SPANFx4Mssim",
            "RealEsr-General-x4v3": "RealEsrx4v3",
            "DeOldify-Artistic": "DeoldifyArt",
            "DeOldify-Stable": "DeoldifyStable",
            "DeOldify-Video": "DeoldifyVideo",
            "DDColor-Artistic": "DDColorArt",
            "DDColor": "DDcolor",
            # Sin modelo ONNX: nitidez adaptativa en PyTorch (equivalente práctico a CAS en shader).
            "CAS-Light": None,
        }
        # LRU v2.Resize for enhance_core (dynamic output sizes; bilinear, antialias=False).
        self._enhance_resize_cache: OrderedDict[tuple, v2.Resize] = OrderedDict()
        self._ENHANCE_RESIZE_CACHE_MAX = 48

    @staticmethod
    def _cas_light_sharpen_rgb01(t: torch.Tensor, strength: float) -> torch.Tensor:
        """
        Nitidez tipo CAS (pasada espacial): refuerza bordes donde hay detalle local;
        atenúa en zonas planas. Entrada/salida RGB float32 en [0, 1], forma [C, H, W].
        """
        if strength <= 0.0:
            return t
        x = t.unsqueeze(0)
        x_pad = F.pad(x, (1, 1, 1, 1), mode="reflect")
        blur = F.avg_pool2d(x_pad, kernel_size=3, stride=1, padding=0)
        delta = x - blur
        gate_src = delta.abs().mean(dim=1, keepdim=True)
        gate = (gate_src * 5.5).clamp(0.0, 1.0)
        out = (x + float(strength) * gate * delta).squeeze(0)
        return torch.clamp(out, 0.0, 1.0)

    def unload_models(self):
        """
        Unloads the currently active enhancer model to free up VRAM.
        This is thread-safe, using the model_lock from models_processor.
        """
        with self.models_processor.model_lock:
            if self.current_enhancer_model:
                self.models_processor.unload_model(self.current_enhancer_model)
                self.current_enhancer_model = None

    def unload_rife_preview_model(self) -> None:
        """Unload RIFE preview-interpolation ONNX session(s) if loaded."""
        with self.models_processor.model_lock:
            for name in RIFE_PREVIEW_MODEL_NAMES:
                if self.models_processor.get_onnx_session(name):
                    self.models_processor.unload_model(name)
            self.current_rife_preview_model = None

    def make_nvidia_framegen(self, high_quality: bool = False) -> NvidiaFrameGenerator:
        device = torch.device(self.models_processor.get_effective_torch_device())
        return NvidiaFrameGenerator(high_quality, device.index or 0)

    def get_nvidia_input_upscaler(
        self, on_ready: Callable[[], None] | None = None
    ) -> NvidiaUpscaler:
        with self._nvidia_upscaler_lock:
            if self._nvidia_upscaler is None:
                device = torch.device(
                    self.models_processor.get_effective_torch_device()
                )
                self._nvidia_upscaler = NvidiaUpscaler(device.index or 0, on_ready)
            return self._nvidia_upscaler

    def unload_nvidia_input_upscaler(self) -> None:
        with self._nvidia_upscaler_lock:
            upscaler, self._nvidia_upscaler = self._nvidia_upscaler, None
        if upscaler is not None:
            upscaler.close()

    def get_nvidia_preview_framegen(self) -> NvidiaFrameGenerator:
        with self._nvidia_framegen_lock:
            if self._nvidia_framegen is None:
                self._nvidia_framegen = self.make_nvidia_framegen()
            return self._nvidia_framegen

    def unload_nvidia_preview_framegen(self) -> None:
        with self._nvidia_framegen_lock:
            framegen, self._nvidia_framegen = self._nvidia_framegen, None
        if framegen is not None:
            framegen.close()

    def _enhancer_output_ort_dtype(self, internal_model_key: str) -> torch.dtype:
        """First ONNX output dtype for an enhancer internal key, or float32 if unavailable."""
        key = self.model_map.get(internal_model_key, internal_model_key)
        if key is None:
            return torch.float32
        mp = self.models_processor
        with mp.model_lock:
            if not mp.get_onnx_session(key):
                mp.load_model(key)
            sess = mp.get_onnx_session(key)
        if not sess or not sess.get_outputs():
            return torch.float32
        outn = sess.get_outputs()[0].name
        return mp.get_ort_io_torch_dtype(key, outn, is_output=True)

    @staticmethod
    def _bgr_hwc_uint8_to_rgb01_nchw(
        arr: np.ndarray, device: torch.device
    ) -> torch.Tensor:
        t = torch.from_numpy(arr).to(device=device, dtype=torch.float32) / 255.0
        t = t[:, :, [2, 1, 0]]  # BGR -> RGB
        return t.permute(2, 0, 1).unsqueeze(0).contiguous()

    @staticmethod
    def _rgb01_nchw_to_bgr_hwc_uint8(t: torch.Tensor) -> np.ndarray:
        t = torch.clamp(t.squeeze(0).permute(1, 2, 0), 0.0, 1.0) * 255.0
        rgb = t.to(dtype=torch.uint8).cpu().numpy()
        return rgb[:, :, ::-1].copy()

    def run_rife_preview_interpolate(
        self,
        img0_bgr: np.ndarray,
        img1_bgr: np.ndarray,
        timestep: float = 0.5,
        model_key: str | None = None,
        strict: bool = False,
    ) -> np.ndarray:
        """
        One RIFE forward between two BGR uint8 HWC frames (same shape). Pads to /32.
        Falls back to 50% linear blend if the model is missing or run fails, unless
        ``strict`` (export): then it raises, so a file is never written half-blended.
        """
        if (
            img0_bgr.shape != img1_bgr.shape
            or img0_bgr.dtype != np.uint8
            or img1_bgr.dtype != np.uint8
        ):
            if strict:
                raise ValueError(
                    "RIFE interpolation needs two uint8 frames of one shape"
                )
            return img1_bgr
        h0, w0 = int(img0_bgr.shape[0]), int(img0_bgr.shape[1])
        mk = model_key or RIFE_PREVIEW_MODEL_NAME
        if mk not in RIFE_PREVIEW_MODEL_NAMES:
            mk = RIFE_PREVIEW_MODEL_NAME
        ort_session = self.models_processor.get_onnx_session(mk)
        if not ort_session:
            print(
                "[INFO] RIFE preview interpolation: loading model (first use; may take a while)…"
            )
            sess = self.models_processor.load_model(mk)
            if sess:
                self.current_rife_preview_model = mk
            ort_session = self.models_processor.get_onnx_session(mk)
        if not ort_session:
            if strict:
                raise RuntimeError(f"RIFE model {mk} could not be loaded")
            return (
                img0_bgr.astype(np.float32) * 0.5 + img1_bgr.astype(np.float32) * 0.5
            ).astype(np.uint8)

        ph = (h0 + _RIFE_ALIGN - 1) // _RIFE_ALIGN * _RIFE_ALIGN
        pw = (w0 + _RIFE_ALIGN - 1) // _RIFE_ALIGN * _RIFE_ALIGN
        device_torch = torch.device(self.models_processor.get_effective_torch_device())

        try:
            t0 = self._bgr_hwc_uint8_to_rgb01_nchw(img0_bgr, device_torch)
            t1 = self._bgr_hwc_uint8_to_rgb01_nchw(img1_bgr, device_torch)
            if ph != h0 or pw != w0:
                t0 = F.pad(t0, (0, pw - w0, 0, ph - h0), mode="reflect")
                t1 = F.pad(t1, (0, pw - w0, 0, ph - h0), mode="reflect")

            in_meta = ort_session.get_inputs()
            out_meta = ort_session.get_outputs()
            n_img0 = in_meta[0].name
            n_img1 = in_meta[1].name
            n_ts = in_meta[2].name
            n_out = out_meta[0].name
            td_ts = self.models_processor.get_ort_io_torch_dtype(
                mk, n_ts, is_output=False, session=ort_session
            )
            td_out = self.models_processor.get_ort_io_torch_dtype(
                mk, n_out, is_output=True, session=ort_session
            )
            out_t = torch.empty(
                (1, 3, ph, pw), dtype=td_out, device=device_torch
            ).contiguous()
            ts = torch.tensor([timestep], dtype=td_ts, device=device_torch).contiguous()

            if self.models_processor.uses_cuda_ep_for_thread():
                io_binding = ort_session.io_binding()
                torch.cuda.current_stream().synchronize()
                dt = self.models_processor.get_ort_bind_device_type()
                cuda_id = self.models_processor.get_ort_bind_input_cuda_device_id()
                t0 = self.models_processor.bind_ort_io_input(
                    io_binding,
                    mk,
                    n_img0,
                    t0,
                    device_type=dt,
                    device_id=cuda_id,
                    session=ort_session,
                )
                t1 = self.models_processor.bind_ort_io_input(
                    io_binding,
                    mk,
                    n_img1,
                    t1,
                    device_type=dt,
                    device_id=cuda_id,
                    session=ort_session,
                )
                ts = self.models_processor.bind_ort_io_input(
                    io_binding,
                    mk,
                    n_ts,
                    ts,
                    device_type=dt,
                    device_id=cuda_id,
                    session=ort_session,
                )
                self.models_processor.bind_ort_io_output(
                    io_binding,
                    mk,
                    n_out,
                    out_t,
                    device_type=dt,
                    device_id=cuda_id,
                    session=ort_session,
                )
                self._run_model_with_lazy_build_check(mk, ort_session, io_binding)
                torch.cuda.current_stream().synchronize()
            else:
                # PERF-003: ORT en CPU / ruta no-CUDA EP — IOBinding (sin session.run + NumPy).
                dt = self.models_processor.get_ort_bind_device_type()
                bind_dev = torch.device("cpu") if dt == "cpu" else device_torch
                if isinstance(bind_dev, str):
                    bind_dev = torch.device(bind_dev)

                def _to_bind(t: torch.Tensor) -> torch.Tensor:
                    tc = t.contiguous()
                    if tc.device != bind_dev:
                        return tc.to(bind_dev, non_blocking=False).contiguous()
                    return tc

                out_b = torch.empty(
                    (1, 3, ph, pw), dtype=td_out, device=bind_dev
                ).contiguous()
                self.models_processor.run_onnx_io_binding(
                    mk,
                    {n_img0: _to_bind(t0), n_img1: _to_bind(t1), n_ts: _to_bind(ts)},
                    {n_out: out_b},
                )
                out_t = out_b.to(
                    device_torch, non_blocking=(device_torch.type == "cuda")
                )

            out_crop = out_t[:, :, :h0, :w0]
            return self._rgb01_nchw_to_bgr_hwc_uint8(out_crop)
        except Exception as e:
            if strict:
                raise
            print(
                f"[WARN] RIFE preview interpolation failed, using blend fallback: {e}"
            )
            return (
                img0_bgr.astype(np.float32) * (1.0 - timestep)
                + img1_bgr.astype(np.float32) * timestep
            ).astype(np.uint8)

    def _run_model_with_lazy_build_check(
        self, model_name: str, ort_session, io_binding
    ):
        """
        Runs the ONNX session with IOBinding, handling TensorRT lazy build dialogs.

        This centralizes the try/finally logic for showing/hiding the build progress
        dialog and includes the critical synchronization steps (Pre and Post inference)
        for CUDA or other devices.

        Args:
            model_name (str): The name of the model being run.
            ort_session: The ONNX Runtime session instance.
            io_binding: The pre-configured IOBinding object.
        """
        # Check if TensorRT is performing its one-time build for this model
        is_lazy_build = self.models_processor.check_and_clear_pending_build(model_name)
        if is_lazy_build:
            # Show a "please wait" dialog to the user
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
            )

        try:
            self.models_processor.run_session_with_iobinding(ort_session, io_binding)
        finally:
            # Always hide the dialog, even if the run fails
            if is_lazy_build:
                self.models_processor.hide_build_dialog.emit()

    def run_enhance_frame_tile_process(
        self, img, enhancer_type, tile_size=256, scale=1
    ):
        """
        Applies a selected enhancement model to an image using a tiling process.
        This is necessary for high-resolution images that don't fit into
        VRAM in one go.

        Args:
            img (torch.Tensor): The input image tensor (B, C, H, W).
            enhancer_type (str): The name of the enhancer to use (e.g., "RealEsrgan-x4-Plus").
            tile_size (int): The size of the square tiles to process.
            scale (int): The upscaling factor of the model (e.g., 2 for x2, 4 for x4).

        Returns:
            torch.Tensor: The enhanced (upscaled or colorized) image tensor.
        """
        # Model loading/unloading is now handled by control_actions.py (UI events).
        # We remove the redundant per-frame logic to prevent conflicts.
        # The 'current_enhancer_model' state is still set by control_actions.

        _, _, height, width = img.shape

        # --- 1. Calculate Tiling and Padding ---

        # Calculate the number of tiles needed
        tiles_x = math.ceil(width / tile_size)
        tiles_y = math.ceil(height / tile_size)

        # Calculate padding required to make the image dimensions divisible by tile_size
        pad_right = (tile_size - (width % tile_size)) % tile_size
        pad_bottom = (tile_size - (height % tile_size)) % tile_size

        # Apply padding to the image if necessary
        if pad_right != 0 or pad_bottom != 0:
            # Use 'constant' padding (black pixels)
            img = torch.nn.functional.pad(
                img, (0, pad_right, 0, pad_bottom), "constant", 0
            )

        # --- 2. Prepare Output Tensor and Select Model ---

        # Create an empty output tensor with the new scaled dimensions
        b, c, h, w = img.shape  # Get new padded dimensions

        # Select the upscaling function based on the enhancer_type
        upscaler_functions = {
            "RealEsrgan-x2-Plus": self.run_realesrganx2,
            "RealEsrgan-x4-Plus": self.run_realesrganx4,
            "BSRGan-x2": self.run_bsrganx2,
            "BSRGan-x4": self.run_bsrganx4,
            "UltraSharp-x4": self.run_ultrasharpx4,
            "UltraMix-x4": self.run_ultramixx4,
            "RealEsr-General-x4v3": self.run_realesrx4v3,
            "SPAN-4x": self.run_spanx4_nomo,
            "SPAN-F-4x": self.run_spanfx4_mssim,
        }

        fn_upscaler = upscaler_functions.get(enhancer_type)

        if not fn_upscaler:  # If the enhancer type is not a valid upscaler
            # Crop the original image back if padding was added, and return it
            if pad_right != 0 or pad_bottom != 0:
                img = v2.functional.crop(img, 0, 0, height, width)
            return img

        internal_key = self.model_map[enhancer_type]
        td_out = self._enhancer_output_ort_dtype(internal_key)
        output = torch.zeros(
            (b, c, h * scale, w * scale),
            dtype=td_out,
            device=self.models_processor.get_effective_torch_device(),
        ).contiguous()

        # --- 3. Process Tiles ---
        # Pre-allocate a single reusable output tile (all tiles have the same size
        # because the image was padded to an exact multiple of tile_size above).
        output_tile = torch.zeros(
            (b, c, tile_size * scale, tile_size * scale),
            dtype=td_out,
            device=self.models_processor.get_effective_torch_device(),
        ).contiguous()

        with torch.no_grad():  # Disable gradient calculation for inference
            # Process tiles
            for j in range(tiles_y):
                for i in range(tiles_x):
                    x_start, y_start = i * tile_size, j * tile_size
                    x_end, y_end = x_start + tile_size, y_start + tile_size

                    # Extract the input tile
                    input_tile = img[:, :, y_start:y_end, x_start:x_end].contiguous()

                    # Run the selected upscaler function into the pre-allocated tile
                    fn_upscaler(input_tile, output_tile)

                    # --- 4. Reassemble Output ---
                    # Calculate coordinates to place the output tile in the main output tensor
                    output_y_start, output_x_start = y_start * scale, x_start * scale
                    output_y_end, output_x_end = (
                        output_y_start + output_tile.shape[2],
                        output_x_start + output_tile.shape[3],
                    )
                    # Place the processed tile into the output tensor
                    output[
                        :, :, output_y_start:output_y_end, output_x_start:output_x_end
                    ] = output_tile

            # Crop the final output to remove the padding that was added
            if pad_right != 0 or pad_bottom != 0:
                output = v2.functional.crop(output, 0, 0, height * scale, width * scale)

        if td_out != torch.float32:
            output = output.float()
        return output

    def _run_enhancer_model(
        self, model_name: str, image: torch.Tensor, output: torch.Tensor
    ):
        """
        Private helper to run any specified enhancer model.

        This function centralizes the logic for:
        1. Translating user-facing model names to internal keys via model_map.
        2. Lazy-loading the model.
        3. Handling model loading errors with a robust fallback.
        4. Setting up IOBinding for inputs and outputs.
        5. Calling the synchronized execution function.

        Args:
            model_name (str): Either a user-facing name (e.g., "RealEsrgan-x4-Plus") or
                              an internal key (e.g., "RealEsrganx4Plus"). model_map is
                              consulted first; if no mapping is found the name is used as-is.
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        # Translate user-facing name to internal model key if applicable
        model_name = self.model_map.get(model_name, model_name)

        # Lazy-load the model if it's not already in memory
        # 1. Thread-safe loading
        with self.models_processor.model_lock:
            if not self.models_processor.get_onnx_session(model_name):
                self.models_processor.load_model(model_name)
            ort_session = self.models_processor.get_onnx_session(model_name)

        if not ort_session:
            # This fix ensures the output tensor is correctly populated instead
            # of containing uninitialized data (garbage).
            print(f"[WARN] Model {model_name} not loaded, skipping enhancer.")

            if image.shape == output.shape:
                # For 1:1 models (like colorizers), just copy the input
                output.copy_(image)
            else:
                # For upscalers, use bilinear interpolation as a fallback
                resized_image = torch.nn.functional.interpolate(
                    image, size=output.shape[-2:], mode="bilinear", align_corners=False
                )
                output.copy_(resized_image)
            return

        # Bind inputs and outputs directly to GPU memory pointers
        io_binding = ort_session.io_binding()

        input_name = ort_session.get_inputs()[0].name
        output_name = ort_session.get_outputs()[0].name

        image = self.models_processor.bind_ort_io_input(
            io_binding,
            model_name,
            input_name,
            image,
            session=ort_session,
        )
        self.models_processor.bind_ort_io_output(
            io_binding,
            model_name,
            output_name,
            output,
            session=ort_session,
        )

        # Nota: no sincronizar aquí por tesela — run_with_iobinding ya bloquea al completar
        # y un sync por tesela multiplicaba el coste (tirones en vídeo). SPAN evita TensorRT EP
        # en models_processor para salida correcta.
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)

    def run_realesrganx2(self, image, output):
        """
        Runs the RealEsrganx2Plus model on a given image tensor.
        This function is typically called per-tile by run_enhance_frame_tile_process.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("RealEsrganx2Plus", image, output)

    def run_realesrganx4(self, image, output):
        """
        Runs the RealEsrganx4Plus model on a given image tensor.
        This function is typically called per-tile by run_enhance_frame_tile_process.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("RealEsrganx4Plus", image, output)

    def run_realesrx4v3(self, image, output):
        """
        Runs the RealEsrx4v3 model on a given image tensor.
        This function is typically called per-tile by run_enhance_frame_tile_process.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("RealEsrx4v3", image, output)

    def run_bsrganx2(self, image, output):
        """
        Runs the BSRGANx2 model on a given image tensor.
        This function is typically called per-tile by run_enhance_frame_tile_process.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("BSRGANx2", image, output)

    def run_bsrganx4(self, image, output):
        """
        Runs the BSRGANx4 model on a given image tensor.
        This function is typically called per-tile by run_enhance_frame_tile_process.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("BSRGANx4", image, output)

    def run_ultrasharpx4(self, image, output):
        """
        Runs the UltraSharpx4 model on a given image tensor.
        This function is typically called per-tile by run_enhance_frame_tile_process.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("UltraSharpx4", image, output)

    def run_ultramixx4(self, image, output):
        """
        Runs the UltraMixx4 model on a given image tensor.
        This function is typically called per-tile by run_enhance_frame_tile_process.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("UltraMixx4", image, output)

    def run_spanx4_nomo(self, image, output):
        """SPAN ×4 (NomosUni multijpg ONNX)."""
        self._run_enhancer_model("SPANx4Nomo", image, output)

    def run_spanfx4_mssim(self, image, output):
        """SPAN ×4 con preentrenado MSSIM (misma topología; opción ligera en la práctica)."""
        self._run_enhancer_model("SPANFx4Mssim", image, output)

    def run_deoldify_artistic(self, image, output):
        """
        Runs the DeoldifyArt (artistic colorization) model on a given image tensor.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("DeoldifyArt", image, output)

    def run_deoldify_stable(self, image, output):
        """
        Runs the DeoldifyStable (stable colorization) model on a given image tensor.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("DeoldifyStable", image, output)

    def run_deoldify_video(self, image, output):
        """
        Runs the DeoldifyVideo (video colorization) model on a given image tensor.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("DeoldifyVideo", image, output)

    def run_ddcolor_artistic(self, image, output):
        """
        Runs the DDColorArt (artistic colorization) model on a given image tensor.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("DDColorArt", image, output)

    def run_ddcolor(self, image, output):
        """
        Runs the DDcolor (general colorization) model on a given image tensor.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("DDcolor", image, output)

    def _get_cached_resize_enhance(
        self,
        h: int,
        w: int,
        *,
        interpolation: v2.InterpolationMode = v2.InterpolationMode.BILINEAR,
        antialias: bool = False,
    ) -> v2.Resize:
        """LRU v2.Resize keyed by (H, W, interpolation, antialias)."""
        hi, wi = int(h), int(w)
        key = (hi, wi, interpolation, antialias)
        d = self._enhance_resize_cache
        if key in d:
            d.move_to_end(key)
            return d[key]
        if len(d) >= self._ENHANCE_RESIZE_CACHE_MAX:
            d.popitem(last=False)
        op = v2.Resize((hi, wi), interpolation=interpolation, antialias=antialias)
        d[key] = op
        return op

    @timed("Frame Enhancer")
    def enhance_core(self, img, control):
        enhancer_type = control["FrameEnhancerTypeSelection"]

        match enhancer_type:
            case "CAS-Light":
                alpha = float(control["FrameEnhancerBlendSlider"]) / 100.0
                if alpha <= 0.0:
                    return img
                image = img.type(torch.float32)
                if torch.max(image) > 255:
                    max_range = 65535.0
                else:
                    max_range = 255.0
                f01 = torch.div(image, max_range)
                # Fuerza base del filtro; el deslizador mezcla con el original.
                strength = 0.45 + 0.95 * alpha
                sharp = self._cas_light_sharpen_rgb01(f01, strength=strength)
                blended = torch.add(
                    torch.mul(sharp, alpha), torch.mul(f01, 1.0 - alpha)
                )
                blended = torch.clamp(blended, 0.0, 1.0).mul(max_range)
                if max_range == 255.0:
                    return blended.type(torch.uint8)
                return blended.type(torch.uint16)

            case (
                "RealEsrgan-x2-Plus"
                | "RealEsrgan-x4-Plus"
                | "BSRGan-x2"
                | "BSRGan-x4"
                | "UltraSharp-x4"
                | "UltraMix-x4"
                | "SPAN-4x"
                | "SPAN-F-4x"
                | "RealEsr-General-x4v3"
            ):
                # SPAN es más ligero que RRDB: teselas mayores = menos pasadas ORT y mejor FPS.
                # 1024→4096 de salida ~201 MiB float32; suele caber; si hay OOM, bajar a 768.
                tile_size = 1024 if enhancer_type in ("SPAN-4x", "SPAN-F-4x") else 512

                if (
                    enhancer_type == "RealEsrgan-x2-Plus"
                    or enhancer_type == "BSRGan-x2"
                ):
                    scale = 2
                else:
                    scale = 4

                image = img.type(torch.float32)
                if torch.max(image) > 255:  # 16-bit image
                    max_range = 65535
                else:
                    max_range = 255

                image = torch.div(image, max_range)
                image = torch.unsqueeze(image, 0).contiguous()

                image = self.run_enhance_frame_tile_process(
                    image, enhancer_type, tile_size=tile_size, scale=scale
                )

                image = torch.squeeze(image)
                image = torch.clamp(image, 0, 1)
                image = torch.mul(image, max_range)

                # Blend
                alpha = float(control["FrameEnhancerBlendSlider"]) / 100.0

                t_scale = self._get_cached_resize_enhance(
                    img.shape[1] * scale,
                    img.shape[2] * scale,
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=False,
                )
                img = t_scale(img)
                img = torch.add(torch.mul(image, alpha), torch.mul(img, 1 - alpha))
                if max_range == 255:
                    img = img.type(torch.uint8)
                else:
                    img = img.type(torch.uint16)

            case "DeOldify-Artistic" | "DeOldify-Stable" | "DeOldify-Video":
                render_factor = 384  # 12 * 32 | highest quality = 20 * 32 == 640

                _, h, w = img.shape
                t_resize_i = self._get_cached_resize_enhance(
                    render_factor,
                    render_factor,
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=False,
                )

                image = t_resize_i(img).type(torch.float32)

                # --- Need Black and White image ---
                r, g, b = image[0], image[1], image[2]
                gray = 0.299 * r + 0.587 * g + 0.114 * b
                image_bw = gray.unsqueeze(0).repeat(3, 1, 1).contiguous()

                image_input = torch.unsqueeze(image_bw, 0)

                _de_key = {
                    "DeOldify-Artistic": "DeoldifyArt",
                    "DeOldify-Stable": "DeoldifyStable",
                    "DeOldify-Video": "DeoldifyVideo",
                }[enhancer_type]
                td_de = self._enhancer_output_ort_dtype(_de_key)
                output = torch.zeros(
                    (image_input.shape),
                    dtype=td_de,
                    device=self.models_processor.get_effective_torch_device(),
                ).contiguous()

                match enhancer_type:
                    case "DeOldify-Artistic":
                        self.run_deoldify_artistic(image_input, output)
                    case "DeOldify-Stable":
                        self.run_deoldify_stable(image_input, output)
                    case "DeOldify-Video":
                        self.run_deoldify_video(image_input, output)

                output = torch.squeeze(output.float())
                t_resize_o = self._get_cached_resize_enhance(
                    h,
                    w,
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=False,
                )
                output = t_resize_o(output)

                if output.max() <= 1.0:
                    output = output * 255.0
                output = torch.clamp(output, 0, 255)

                img_float = img.type(torch.float32)

                output_yuv = faceutil.rgb_to_yuv(output, normalize=True)
                hires_yuv = faceutil.rgb_to_yuv(img_float, normalize=True)

                hires_yuv[1:3, :, :] = output_yuv[1:3, :, :]

                hires_rgb = faceutil.yuv_to_rgb(hires_yuv, normalize=True)

                alpha = float(control["FrameEnhancerBlendSlider"]) / 100.0
                blended = torch.add(
                    torch.mul(hires_rgb, alpha), torch.mul(img_float, 1 - alpha)
                )

                img = torch.clamp(blended, 0, 255).type(torch.uint8)

            case "DDColor-Artistic" | "DDColor":
                render_factor = 384  # Restored to 384 as expected by your model export

                # Removed manual normalization, letting faceutil handle the 0-255 range
                orig_l = faceutil.rgb_to_lab(img, True)
                orig_l = orig_l[0:1, :, :]  # (1, h, w)

                # Resize per il modello
                t_resize_i = self._get_cached_resize_enhance(
                    render_factor,
                    render_factor,
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=False,
                )
                image = t_resize_i(img)

                # Removed manual normalization
                img_l = faceutil.rgb_to_lab(image, True)

                img_l = img_l[0:1, :, :]  # (1, render_factor, render_factor)
                img_gray_lab = torch.cat(
                    (img_l, torch.zeros_like(img_l), torch.zeros_like(img_l)), dim=0
                )  # (3, render_factor, render_factor)

                img_gray_rgb = faceutil.lab_to_rgb(img_gray_lab)

                tensor_gray_rgb = torch.unsqueeze(
                    img_gray_rgb.type(torch.float32), 0
                ).contiguous()

                _dd_key = (
                    "DDColorArt" if enhancer_type == "DDColor-Artistic" else "DDcolor"
                )
                td_ab = self._enhancer_output_ort_dtype(_dd_key)
                # Prepara il tensore per il modello (Added contiguous for safe VRAM binding)
                output_ab = torch.zeros(
                    (1, 2, render_factor, render_factor),
                    dtype=td_ab,
                    device=self.models_processor.get_effective_torch_device(),
                ).contiguous()

                # Esegui il modello
                match enhancer_type:
                    case "DDColor-Artistic":
                        self.run_ddcolor_artistic(
                            tensor_gray_rgb, output_ab
                        )  # Safe wrapper
                    case "DDColor":
                        self.run_ddcolor(tensor_gray_rgb, output_ab)  # Safe wrapper

                output_ab = output_ab.squeeze(
                    0
                ).float()  # (2, render_factor, render_factor)

                t_resize_o = self._get_cached_resize_enhance(
                    img.size(1),
                    img.size(2),
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=False,
                )
                output_lab_resize = t_resize_o(output_ab)

                # Combina il canale L originale con il risultato del modello
                output_lab = torch.cat(
                    (orig_l, output_lab_resize), dim=0
                )  # (3, original_H, original_W)

                # Convert LAB to RGB
                output_rgb = faceutil.lab_to_rgb(
                    output_lab, True
                )  # (3, original_H, original_W)

                # Miscela le immagini
                alpha = float(control["FrameEnhancerBlendSlider"]) / 100.0
                blended_img = torch.add(
                    torch.mul(output_rgb, alpha), torch.mul(img, 1 - alpha)
                )

                # Converti in uint8
                img = blended_img.type(torch.uint8)

        return img
